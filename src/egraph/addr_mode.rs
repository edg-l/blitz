use smallvec::smallvec;

use crate::egraph::egraph::{EGraph, NodeSnap};
use crate::egraph::enode::ENode;
use crate::egraph::rewrite::{Equivalents, NodeRule};
use crate::ir::op::{ClassId, MachOp, Op, PureOp};
use crate::ir::types::Type;

pub(crate) const RULES: &[(&str, NodeRule)] = &[
    ("addr", addr),
    ("lea", lea),
    // Add(Add(a, Shl(b, Iconst(n))), Iconst(d)) -> X86Lea4(a, b, 2^n, d)
    ("three_component_lea", three_component_lea),
];

/// Valid x86-64 scales.
fn is_valid_scale(s: u8) -> bool {
    matches!(s, 1 | 2 | 4 | 8)
}

// ── Addr formation rules ──────────────────────────────────────────────────────

fn addr(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let mut equal = Equivalents::new();
    let class_id = snap.class_id;
    if snap.op != Op::Pure(PureOp::Add) || snap.children.len() != 2 {
        return equal;
    }

    // Addr formation only applies to I64 pointer arithmetic.
    let class_ty = egraph
        .class(egraph.unionfind.find_immutable(class_id))
        .ty
        .clone();
    if class_ty != Type::I64 {
        return equal;
    }

    let base = snap.children[0];
    let rhs = snap.children[1];

    // Pattern 1: Add(base, Iconst(d)) -> Addr{scale:1, disp:d}(base, NONE)
    //   where d fits i32
    if let Some((d, _)) = egraph.get_constant(rhs)
        && d >= i32::MIN as i64
        && d <= i32::MAX as i64
    {
        // Add(Addr{s, d0}(b, i), Iconst(d)) -> Addr{s, d0 + d}(b, i)
        //
        // Every `Addr` is priced zero, and extraction keeps the first of equals.
        // This form comes first because the one below names an address inside an
        // address, which takes a `lea` of its own.
        let base_canon = egraph.unionfind.find_immutable(base);
        let inner: Vec<ENode> = egraph
            .class(base_canon)
            .nodes
            .iter()
            .filter(|n| n.children.get(1).is_some_and(|&i| i != ClassId::NONE))
            .cloned()
            .collect();
        for node in inner {
            if let Op::Pure(PureOp::Addr { scale, disp }) = node.op
                && scale != 1
                && let Some(disp) = i64::from(disp)
                    .checked_add(d)
                    .and_then(|sum| i32::try_from(sum).ok())
            {
                let addr = egraph.add(ENode {
                    op: Op::Pure(PureOp::Addr { scale, disp }),
                    children: node.children,
                });
                equal.push(addr);
            }
        }
        let addr = egraph.add(ENode {
            op: Op::Pure(PureOp::Addr {
                scale: 1,
                disp: d as i32,
            }),
            children: smallvec![base, ClassId::NONE],
        });
        equal.push(addr);
    }

    // Pattern 2: Add(base, Shl(idx, Iconst(n))) -> Addr{scale:2^n, disp:0}(base, idx)
    //   for n in {1,2,3}
    {
        let rhs_canon = egraph.unionfind.find_immutable(rhs);
        let rhs_class = egraph.class(rhs_canon);
        let rhs_nodes: Vec<_> = rhs_class.nodes.clone();
        for rhs_node in &rhs_nodes {
            if rhs_node.op == Op::Pure(PureOp::Shl) && rhs_node.children.len() == 2 {
                let idx = rhs_node.children[0];
                let shift = rhs_node.children[1];
                if let Some((n, _)) = egraph.get_constant(shift)
                    && matches!(n, 1..=3)
                {
                    let scale = 1u8 << n;
                    let addr = egraph.add(ENode {
                        op: Op::Pure(PureOp::Addr { scale, disp: 0 }),
                        children: smallvec![base, idx],
                    });
                    equal.push(addr);
                }
            }
            // Pattern: Add(base, Mul(idx, Iconst(s))) -> Addr{scale:s, disp:0}(base, idx)
            //   for s in {2,4,8}
            if rhs_node.op == Op::Pure(PureOp::Mul) && rhs_node.children.len() == 2 {
                let [mc0, mc1] = [rhs_node.children[0], rhs_node.children[1]];
                let (scale_opt, idx) = if let Some((s, _)) = egraph.get_constant(mc1) {
                    if s > 0 && s <= 8 {
                        (Some(s as u8), mc0)
                    } else {
                        (None, mc0)
                    }
                } else if let Some((s, _)) = egraph.get_constant(mc0) {
                    if s > 0 && s <= 8 {
                        (Some(s as u8), mc1)
                    } else {
                        (None, mc1)
                    }
                } else {
                    (None, mc0)
                };
                if let Some(s) = scale_opt
                    && is_valid_scale(s)
                    && s != 1
                {
                    let addr = egraph.add(ENode {
                        op: Op::Pure(PureOp::Addr { scale: s, disp: 0 }),
                        children: smallvec![base, idx],
                    });
                    equal.push(addr);
                }
            }
        }
    }

    // Pattern 3: Add(base, idx) -> Addr{scale:1, disp:0}(base, idx) [generic]
    {
        let addr = egraph.add(ENode {
            op: Op::Pure(PureOp::Addr { scale: 1, disp: 0 }),
            children: smallvec![base, rhs],
        });
        equal.push(addr);
    }
    equal
}

// ── LEA formation rules ───────────────────────────────────────────────────────

fn lea(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let mut equal = Equivalents::new();

    match &snap.op {
        // Add(a, b) -> X86Lea2(a, b)
        Op::Pure(PureOp::Add) if snap.children.len() == 2 => {
            let a = snap.children[0];
            let b = snap.children[1];
            // Apply LEA to I32 and I64 operands (no byte/word form)
            let a_ty = egraph.class(egraph.unionfind.find_immutable(a)).ty.clone();
            let b_ty = egraph.class(egraph.unionfind.find_immutable(b)).ty.clone();
            if matches!(a_ty, Type::I32 | Type::I64) && a_ty == b_ty {
                let lea2 = egraph.add(ENode {
                    op: Op::Mach(MachOp::X86Lea2),
                    children: smallvec![a, b],
                });
                equal.push(lea2);
            }

            // Add(a, Shl(b, Iconst(n))) -> X86Lea3(a, b, 2^n) for n in {1,2,3}
            let rhs_canon = egraph.unionfind.find_immutable(b);
            let rhs_nodes: Vec<_> = egraph.class(rhs_canon).nodes.clone();
            for rhs_node in &rhs_nodes {
                if rhs_node.op == Op::Pure(PureOp::Shl) && rhs_node.children.len() == 2 {
                    let idx = rhs_node.children[0];
                    let shift = rhs_node.children[1];
                    if let Some((n, _)) = egraph.get_constant(shift)
                        && matches!(n, 1..=3)
                    {
                        let scale = 1u8 << n;
                        let idx_ty = egraph
                            .class(egraph.unionfind.find_immutable(idx))
                            .ty
                            .clone();
                        if matches!(a_ty, Type::I32 | Type::I64) && a_ty == idx_ty {
                            let lea3 = egraph.add(ENode {
                                op: Op::Mach(MachOp::X86Lea3 { scale }),
                                children: smallvec![a, idx],
                            });
                            equal.push(lea3);
                        }
                    }
                }
            }

            // Add(a, Iconst(d)) -> X86Lea4(a, NONE, 1, d)
            if let Some((d, _)) = egraph.get_constant(b)
                && d >= i32::MIN as i64
                && d <= i32::MAX as i64
                && matches!(a_ty, Type::I32 | Type::I64)
            {
                let lea4 = egraph.add(ENode {
                    op: Op::Mach(MachOp::X86Lea4 {
                        scale: 1,
                        disp: d as i32,
                    }),
                    children: smallvec![a, ClassId::NONE],
                });
                equal.push(lea4);
            }
        }

        // Mul(a, 3) -> X86Lea3(a, a, 2)
        // Mul(a, 5) -> X86Lea3(a, a, 4)
        // Mul(a, 9) -> X86Lea3(a, a, 8)
        Op::Pure(PureOp::Mul) if snap.children.len() == 2 => {
            let a = snap.children[0];
            let b = snap.children[1];
            let (val_opt, base) = if let Some((v, _)) = egraph.get_constant(b) {
                (Some(v), a)
            } else if let Some((v, _)) = egraph.get_constant(a) {
                (Some(v), b)
            } else {
                (None, a)
            };
            let base_ty = egraph
                .class(egraph.unionfind.find_immutable(base))
                .ty
                .clone();
            if !matches!(base_ty, Type::I32 | Type::I64) {
                return equal;
            }
            if let Some(val) = val_opt {
                let scale: Option<u8> = match val {
                    3 => Some(2),
                    5 => Some(4),
                    9 => Some(8),
                    _ => None,
                };
                if let Some(s) = scale {
                    let lea3 = egraph.add(ENode {
                        op: Op::Mach(MachOp::X86Lea3 { scale: s }),
                        children: smallvec![base, base],
                    });
                    equal.push(lea3);
                }
            }
        }

        _ => {}
    }
    equal
}

fn three_component_lea(egraph: &mut EGraph, snap: &NodeSnap) -> Equivalents {
    let mut equal = Equivalents::new();
    if snap.op != Op::Pure(PureOp::Add) || snap.children.len() != 2 {
        return equal;
    }

    let outer_lhs = snap.children[0];
    let outer_rhs = snap.children[1];

    // Outer must have a constant displacement on one side
    let (disp_opt, inner_class) = if let Some((d, _)) = egraph.get_constant(outer_rhs) {
        (Some(d), outer_lhs)
    } else if let Some((d, _)) = egraph.get_constant(outer_lhs) {
        (Some(d), outer_rhs)
    } else {
        (None, outer_lhs)
    };

    let Some(disp) = disp_opt else { return equal };
    if disp < i32::MIN as i64 || disp > i32::MAX as i64 {
        return equal;
    }

    // Inner must be Add(a, Shl(b, Iconst(n)))
    let inner_canon = egraph.unionfind.find_immutable(inner_class);
    let inner_nodes: Vec<_> = egraph.class(inner_canon).nodes.clone();
    for inner_node in &inner_nodes {
        if inner_node.op != Op::Pure(PureOp::Add) || inner_node.children.len() != 2 {
            continue;
        }
        let [ia, ib] = [inner_node.children[0], inner_node.children[1]];

        // Check which child is Shl
        let (shl_class, base) = {
            let ia_canon = egraph.unionfind.find_immutable(ia);
            let ia_nodes: Vec<_> = egraph.class(ia_canon).nodes.clone();
            let has_shl_ia = ia_nodes
                .iter()
                .any(|n| n.op == Op::Pure(PureOp::Shl) && n.children.len() == 2);
            if has_shl_ia { (ia, ib) } else { (ib, ia) }
        };

        let shl_canon = egraph.unionfind.find_immutable(shl_class);
        let shl_nodes: Vec<_> = egraph.class(shl_canon).nodes.clone();
        for shl_node in &shl_nodes {
            if shl_node.op != Op::Pure(PureOp::Shl) || shl_node.children.len() != 2 {
                continue;
            }
            let idx = shl_node.children[0];
            let shift = shl_node.children[1];
            let Some((n, _)) = egraph.get_constant(shift) else {
                continue;
            };
            if !matches!(n, 1..=3) {
                continue;
            }
            let scale = 1u8 << n;
            let base_ty = egraph
                .class(egraph.unionfind.find_immutable(base))
                .ty
                .clone();
            let idx_ty = egraph
                .class(egraph.unionfind.find_immutable(idx))
                .ty
                .clone();
            if !matches!(base_ty, Type::I32 | Type::I64) || base_ty != idx_ty {
                continue;
            }
            let lea4 = egraph.add(ENode {
                op: Op::Mach(MachOp::X86Lea4 {
                    scale,
                    disp: disp as i32,
                }),
                children: smallvec![base, idx],
            });
            equal.push(lea4);
        }
    }
    equal
}

#[cfg(test)]
mod tests {
    use smallvec::smallvec;

    use super::*;
    use crate::egraph::enode::ENode;

    fn iconst(g: &mut EGraph, v: i64) -> ClassId {
        g.add(ENode {
            op: Op::Pure(PureOp::Iconst(v, Type::I64)),
            children: smallvec![],
        })
    }

    /// An opaque `I64` value: a parameter, which no rule can fold the way it
    /// would fold a constant standing in for one.
    fn var(g: &mut EGraph) -> ClassId {
        static COUNTER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let idx = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        g.add(ENode {
            op: Op::Pure(PureOp::Param(idx, Type::I64)),
            children: smallvec![],
        })
    }

    // 4.17: Add(base, Iconst(16)) -> Addr(base, NONE, 1, 16)
    #[test]
    fn addr_base_plus_disp() {
        let mut g = EGraph::with_rules();
        let base = var(&mut g);
        let disp = iconst(&mut g, 16);
        let add = g.add(ENode {
            op: Op::Pure(PureOp::Add),
            children: smallvec![base, disp],
        });
        g.rebuild();

        let addr = g.add(ENode {
            op: Op::Pure(PureOp::Addr { scale: 1, disp: 16 }),
            children: smallvec![base, ClassId::NONE],
        });
        assert_eq!(g.find(add), g.find(addr));
    }

    // 4.17: Add(base, Shl(idx, Iconst(3))) -> Addr(base, idx, 8, 0)
    #[test]
    fn addr_base_plus_scaled_index() {
        let mut g = EGraph::with_rules();
        let base = var(&mut g);
        let idx = var(&mut g);
        let three = iconst(&mut g, 3);
        let shl = g.add(ENode {
            op: Op::Pure(PureOp::Shl),
            children: smallvec![idx, three],
        });
        let add = g.add(ENode {
            op: Op::Pure(PureOp::Add),
            children: smallvec![base, shl],
        });
        g.rebuild();

        let addr = g.add(ENode {
            op: Op::Pure(PureOp::Addr { scale: 8, disp: 0 }),
            children: smallvec![base, idx],
        });
        assert_eq!(g.find(add), g.find(addr));
    }

    // 4.17: invalid scale 6 rejected — no Addr{scale:6} created
    #[test]
    fn addr_invalid_scale_rejected() {
        let mut g = EGraph::with_rules();
        let base = var(&mut g);
        let idx = var(&mut g);
        let six = iconst(&mut g, 6);
        let mul = g.add(ENode {
            op: Op::Pure(PureOp::Mul),
            children: smallvec![idx, six],
        });
        let _add = g.add(ENode {
            op: Op::Pure(PureOp::Add),
            children: smallvec![base, mul],
        });
        g.rebuild();

        // Verify no Addr{scale:6} was created
        for class in &g.classes {
            for node in &class.nodes {
                if let Op::Pure(PureOp::Addr { scale: 6, .. }) = node.op {
                    panic!("Addr with invalid scale=6 was created");
                }
            }
        }
    }

    // 4.17: Add(base, idx) -> Addr(base, idx, 1, 0)
    #[test]
    fn addr_base_plus_index() {
        let mut g = EGraph::with_rules();
        let base = var(&mut g);
        let idx = var(&mut g);
        let add = g.add(ENode {
            op: Op::Pure(PureOp::Add),
            children: smallvec![base, idx],
        });
        g.rebuild();

        let addr = g.add(ENode {
            op: Op::Pure(PureOp::Addr { scale: 1, disp: 0 }),
            children: smallvec![base, idx],
        });
        assert_eq!(g.find(add), g.find(addr));
    }

    // 4.17: Mul(a, 5) -> X86Lea3(a, a, 4)
    #[test]
    fn mul5_lea3() {
        let mut g = EGraph::with_rules();
        let a = var(&mut g);
        let five = iconst(&mut g, 5);
        let mul = g.add(ENode {
            op: Op::Pure(PureOp::Mul),
            children: smallvec![a, five],
        });
        g.rebuild();

        let lea3 = g.add(ENode {
            op: Op::Mach(MachOp::X86Lea3 { scale: 4 }),
            children: smallvec![a, a],
        });
        assert_eq!(g.find(mul), g.find(lea3));
    }

    // 4.17: Three-component: Add(Add(a, Shl(b, 2)), Iconst(16)) -> X86Lea4(a, b, 4, 16)
    #[test]
    fn three_component_lea4() {
        let mut g = EGraph::with_rules();
        let a = var(&mut g);
        let b = var(&mut g);
        let two = iconst(&mut g, 2);
        let sixteen = iconst(&mut g, 16);
        let shl = g.add(ENode {
            op: Op::Pure(PureOp::Shl),
            children: smallvec![b, two],
        });
        let inner_add = g.add(ENode {
            op: Op::Pure(PureOp::Add),
            children: smallvec![a, shl],
        });
        let outer_add = g.add(ENode {
            op: Op::Pure(PureOp::Add),
            children: smallvec![inner_add, sixteen],
        });
        // Run two passes so inner add gets its Addr/LEA forms first
        g.rebuild();
        g.rebuild();

        let lea4 = g.add(ENode {
            op: Op::Mach(MachOp::X86Lea4 { scale: 4, disp: 16 }),
            children: smallvec![a, b],
        });
        assert_eq!(g.find(outer_add), g.find(lea4));
    }
}
