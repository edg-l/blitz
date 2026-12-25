use std::collections::BTreeMap;

use smallvec::SmallVec;

use crate::egraph::EGraph;
use crate::egraph::enode::ENode;
use crate::ir::effectful::{BlockId, EffectfulOp};
use crate::ir::function::{BasicBlock, Function, StackSlot};
use crate::ir::op::{ClassId, Op, PseudoOp, PureOp};
use crate::ir::source::{Line, LocalVariable, Scope, ScopeId};

/// Context for remapping ClassIds, BlockIds, stack slots, and UIDs
/// when importing a callee's e-graph and blocks into a caller.
pub struct RemapContext {
    pub class_map: BTreeMap<ClassId, ClassId>,
    pub block_map: BTreeMap<BlockId, BlockId>,
    pub slot_offset: u32,
    pub uid_offset: u32,
    /// Where the callee's machine code goes in the caller's list: at its end.
    pub code_offset: u32,
    /// The call that the copy stands in place of, or none when it is no call's callee.
    pub call: Option<ScopeId>,
    /// Where the callee's scopes go in the caller's list: at its end.
    pub scope_offset: u32,
}

impl RemapContext {
    /// Create a new remap context. Seeds `class_map` with callee param -> call arg mappings.
    /// `call` is in the caller's list already.
    pub fn new(
        caller: &Function,
        callee: &Function,
        call_args: &[ClassId],
        call: Option<ScopeId>,
    ) -> Self {
        let slot_offset = caller.stack_slots.len() as u32;
        let uid_offset = max_uid_in_function(caller) + 1;

        // Map callee block IDs to new IDs starting past the caller's max block ID.
        // Using blocks.len() would collide when IDs are non-sequential (e.g. after LICM).
        let block_base = caller.blocks.iter().map(|b| b.id).max().unwrap_or(0) + 1;
        let mut block_map = BTreeMap::new();
        for (i, block) in callee.blocks.iter().enumerate() {
            block_map.insert(block.id, block_base + i as u32);
        }

        // Seed class_map: callee param i -> call argument i. A parameter can have been merged
        // with another value since, whose class then stands for both.
        let graph = callee.egraph.as_ref();
        let mut class_map = BTreeMap::new();
        for (i, &callee_param_id) in callee.param_class_ids.iter().enumerate() {
            if i < call_args.len() {
                class_map.insert(callee_param_id, call_args[i]);
                if let Some(graph) = graph {
                    class_map.insert(graph.find_immutable(callee_param_id), call_args[i]);
                }
            }
        }

        Self {
            class_map,
            block_map,
            slot_offset,
            uid_offset,
            code_offset: caller.machine_code.len() as u32,
            call,
            scope_offset: caller.source.scopes.len() as u32,
        }
    }

    /// Import all e-nodes from the callee e-graph into the caller e-graph.
    /// Walks ClassIds 0..N in order, each class behind the children a merge gave it that have
    /// higher ones. Param nodes are skipped (must be pre-seeded).
    pub fn import_egraph(&mut self, caller_egraph: &mut EGraph, callee_egraph: &EGraph) {
        // First pass: import all non-empty classes (canonical representatives).
        let mut waiting: Vec<ClassId> = Vec::new();
        let mut next = 0;
        while let Some(callee_class_id) = waiting.pop().or_else(|| {
            next += 1;
            (next <= callee_egraph.classes.len()).then(|| ClassId(next as u32 - 1))
        }) {
            let class_idx = callee_class_id.0 as usize;
            let eclass = &callee_egraph.classes[class_idx];

            if self.class_map.contains_key(&callee_class_id) {
                continue;
            }

            if eclass.nodes.is_empty() {
                continue; // merged away, handle in second pass
            }

            let enode = &eclass.nodes[0];
            let mapped_as = |child: ClassId| match self.class_map.get(&child) {
                Some(_) => child,
                None => callee_egraph.unionfind.find_immutable(child),
            };
            let children: SmallVec<[ClassId; 2]> = enode
                .children
                .iter()
                .map(|&child| match child {
                    ClassId::NONE => child,
                    child => mapped_as(child),
                })
                .collect();
            let missing =
                |child: &&ClassId| **child != ClassId::NONE && !self.class_map.contains_key(child);
            if let Some(&child) = children.iter().find(missing) {
                assert!(
                    !waiting.contains(&child),
                    "import_egraph: ClassId({}) is computed from itself",
                    child.0
                );
                waiting.extend([callee_class_id, child]);
                continue;
            }

            // Param nodes must have been pre-seeded; panic if we encounter one unmapped.
            if matches!(enode.op, Op::Pure(PureOp::Param(..))) {
                panic!(
                    "import_egraph: encountered unmapped Param node at ClassId({})",
                    class_idx
                );
            }

            // Rewrite the op.
            let new_op = match &enode.op {
                Op::Pure(PureOp::BlockParam(block_id, idx, ty)) => {
                    let new_block = self.remap_block_id(*block_id);
                    Op::Pure(PureOp::BlockParam(new_block, *idx, ty.clone()))
                }
                Op::Pseudo(PseudoOp::LoadResult(uid, ty)) => {
                    Op::Pseudo(PseudoOp::LoadResult(uid + self.uid_offset, ty.clone()))
                }
                Op::Pseudo(PseudoOp::CallResult(uid, ty, conv)) => Op::Pseudo(
                    PseudoOp::CallResult(uid + self.uid_offset, ty.clone(), *conv),
                ),
                Op::Pseudo(PseudoOp::SecondResult(uid, ty, reg)) => Op::Pseudo(
                    PseudoOp::SecondResult(uid + self.uid_offset, ty.clone(), *reg),
                ),
                Op::Pseudo(PseudoOp::SyncResult(uid, op, ty)) => {
                    let op = op.with_code_offset(self.code_offset);
                    Op::Pseudo(PseudoOp::SyncResult(uid + self.uid_offset, op, ty.clone()))
                }
                Op::Pseudo(PseudoOp::StackAddr(slot)) => {
                    Op::Pseudo(PseudoOp::StackAddr(slot + self.slot_offset))
                }
                other => other.clone(),
            };

            // Remap children.
            let new_children = children.iter().map(|&c| self.remap_class_id(c)).collect();

            let new_enode = ENode {
                op: new_op,
                children: new_children,
            };
            caller_egraph.line = self.remap_line(eclass.line);
            let new_class_id = caller_egraph.add(new_enode);
            self.class_map.insert(callee_class_id, new_class_id);
        }

        caller_egraph.line = Line::NONE;

        // Second pass: map empty (merged-away) classes to their canonical representative's mapping.
        for class_idx in 0..callee_egraph.classes.len() {
            let callee_class_id = ClassId(class_idx as u32);
            if self.class_map.contains_key(&callee_class_id) {
                continue;
            }
            let canonical = callee_egraph.unionfind.find_immutable(callee_class_id);
            if let Some(&mapped) = self.class_map.get(&canonical) {
                self.class_map.insert(callee_class_id, mapped);
            }
        }
    }

    /// Look up a remapped ClassId. Panics if not found.
    pub fn remap_class_id(&self, id: ClassId) -> ClassId {
        if id == ClassId::NONE {
            return ClassId::NONE;
        }
        *self
            .class_map
            .get(&id)
            .unwrap_or_else(|| panic!("remap_class_id: ClassId({}) not in class_map", id.0))
    }

    /// Remap a BlockId through the block_map. Panics if not found.
    pub fn remap_block_id(&self, id: BlockId) -> BlockId {
        *self
            .block_map
            .get(&id)
            .unwrap_or_else(|| panic!("remap_block_id: BlockId({}) not in block_map", id))
    }

    /// A callee's line in the caller's terms: the callee's own scope is that of
    /// [`Self::call`].
    pub fn remap_line(&self, line: Line) -> Line {
        if line == Line::NONE {
            return line;
        }
        let scope = match line.scope {
            Some(ScopeId(inner)) => Some(ScopeId(inner + self.scope_offset)),
            None => self.call,
        };
        Line { scope, ..line }
    }

    /// A callee's scopes in the caller's terms, to go at the end of its list.
    pub fn remap_scopes(&self, callee: &Function) -> Vec<Scope> {
        let remapped = |scope: &Scope| Scope {
            at: self.remap_line(scope.at),
            kind: scope.kind.clone(),
        };
        callee.source.scopes.iter().map(remapped).collect()
    }

    /// A callee's variables in the caller's terms.
    pub fn remap_variables(&self, callee: &Function) -> Vec<LocalVariable> {
        let remapped = |variable: &LocalVariable| LocalVariable {
            slot: StackSlot(variable.slot.0 + self.slot_offset),
            declared: self.remap_line(variable.declared),
            ..variable.clone()
        };
        callee.source.variables.iter().map(remapped).collect()
    }

    /// A callee's op in the caller's terms: every class, block and line it names,
    /// remapped.
    pub fn remap_effectful_op(&self, op: &EffectfulOp) -> EffectfulOp {
        let mut op = op.clone();
        op.for_each_class_id_mut(|id| *id = self.remap_class_id(*id));
        op.for_each_target_mut(|block| *block = self.remap_block_id(*block));
        if let EffectfulOp::Sync { op, .. } = &mut op {
            *op = op.with_code_offset(self.code_offset);
        }
        if let Some(line) = op.line_mut() {
            *line = self.remap_line(*line);
        }
        op
    }

    /// Remap callee blocks, producing new BasicBlocks with remapped IDs and ops.
    pub fn remap_blocks(&self, callee: &Function) -> Vec<BasicBlock> {
        callee
            .blocks
            .iter()
            .map(|block| {
                let new_id = self.remap_block_id(block.id);
                let new_ops: Vec<EffectfulOp> = block
                    .ops
                    .iter()
                    .map(|op| self.remap_effectful_op(op))
                    .collect();
                let mut new_block = BasicBlock::new(new_id, block.param_types.clone());
                new_block.ops = new_ops;
                new_block
            })
            .collect()
    }
}

/// Returns the highest UID a `LoadResult`, `SyncResult` or `CallResult` of `func` carries.
fn max_uid_in_function(func: &Function) -> u32 {
    let mut max_uid = 0u32;

    // Scan e-graph nodes.
    if let Some(egraph) = &func.egraph {
        for eclass in &egraph.classes {
            for enode in &eclass.nodes {
                match &enode.op {
                    Op::Pseudo(PseudoOp::LoadResult(uid, _))
                    | Op::Pseudo(PseudoOp::SyncResult(uid, _, _))
                    | Op::Pseudo(PseudoOp::SecondResult(uid, ..))
                    | Op::Pseudo(PseudoOp::CallResult(uid, ..)) => {
                        max_uid = max_uid.max(*uid);
                    }
                    _ => {}
                }
            }
        }
    }

    max_uid
}
