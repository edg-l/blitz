use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};

use crate::ir::call_conv::CallConv;
use crate::stress::{self, Part};
use crate::x86::abi::SCRATCH_GPR;
use crate::x86::reg::{Reg, RegClass};

use super::interference::InterferenceGraph;

// ── MCS ordering ───────────────────────────────────────────────────────

/// Maximum Cardinality Search: process vertices in order of maximum
/// already-processed neighbors. Returns a simplicial elimination ordering.
///
/// For chordal graphs (which SSA interference graphs are), greedy coloring
/// in reverse MCS order is optimal.
pub fn mcs_ordering(graph: &InterferenceGraph) -> Vec<usize> {
    let n = graph.num_vregs;
    if n == 0 {
        return vec![];
    }

    // weight[v] = number of already-processed neighbors of v.
    let mut weight = vec![0usize; n];
    let mut processed = vec![false; n];
    let mut ordering = Vec::with_capacity(n);

    // Which vertex has the highest weight, kept in a heap rather than found by
    // scanning every vertex at every step -- that scan is quadratic in the
    // number of VRegs, and on a function with 16161 values it was the single
    // hottest thing in the compiler.
    //
    // Entries are never updated in place; a vertex is pushed again whenever its
    // weight rises, and an entry whose weight no longer matches the vertex's is
    // skipped when it surfaces. The total number of pushes is the number of
    // vertices plus the sum of their degrees.
    //
    // `Reverse` on the index reproduces the scan's tie-break exactly: highest
    // weight first, and the smallest index among equal weights. The ordering
    // decides the colours, so anything else here changes the emitted code.
    let mut queue: BinaryHeap<(usize, Reverse<usize>)> = BinaryHeap::with_capacity(n);
    for v in 0..n {
        queue.push((0, Reverse(v)));
    }

    for _ in 0..n {
        let v = loop {
            let (w, Reverse(cand)) = queue.pop().expect("at least one unprocessed vertex");
            if !processed[cand] && weight[cand] == w {
                break cand;
            }
        };

        processed[v] = true;
        ordering.push(v);

        // Update weights of unprocessed neighbors.
        for neighbor in &graph.adj[v] {
            if !processed[neighbor] {
                weight[neighbor] += 1;
                queue.push((weight[neighbor], Reverse(neighbor)));
            }
        }
    }

    ordering
}

// ── Greedy coloring ────────────────────────────────────────────────────

pub struct ColoringResult {
    /// The color of each VReg, by index.
    pub colors: Vec<u32>,
    /// One more than the highest color used.
    pub chromatic_number: u32,
}

/// Panic when two interfering VRegs are pre-colored to the same color.
///
/// A pre-coloring is applied unconditionally -- it is a constraint the colorer
/// obeys, not a preference it weighs -- so a conflicting pair is a decision made
/// before coloring and cannot be recovered from afterwards. Without this the
/// pair leaves coloring looking well-formed and only surfaces much later, as a
/// register holding the wrong value.
///
/// Runs under `BLITZ_VERIFY` only: the scan is quadratic in the pre-colored set.
fn check_precolorings(graph: &InterferenceGraph, pre_coloring: &BTreeMap<usize, u32>, n: usize) {
    if !crate::verify::is_enabled() {
        return;
    }
    let by_color: Vec<(usize, u32)> = pre_coloring
        .iter()
        .filter(|&(&v, _)| v < n)
        .map(|(&v, &c)| (v, c))
        .collect();
    for (i, &(va, ca)) in by_color.iter().enumerate() {
        for &(vb, cb) in &by_color[i + 1..] {
            if ca == cb && graph.adj[va].contains(vb) {
                panic!(
                    "BLITZ_VERIFY: VReg {va} and VReg {vb} interfere but are both \
                     pre-colored to color {ca}"
                );
            }
        }
    }
}

/// What a VReg would like to share a colour with, and why it is worth having.
///
/// x86 two-address arithmetic reads and writes one register, so `lower`
/// emits `mov dst, operand[0]` for every op in `Op::two_address_src` whose
/// result did not get its first operand's register. That copy does not exist
/// when the allocator runs -- lowering inserts it afterwards -- so coalescing
/// never sees it and cannot remove it. Colouring the two alike is the only
/// point at which it can be avoided, and on the `bench` kernels 246 of 875
/// emitted register-to-register moves are exactly this pattern.
///
/// A hint is only ever a preference: the forbidden set still decides what is
/// legal, so an unsatisfiable hint costs nothing but the copy it wanted to save.
pub type ColorHints = BTreeMap<usize, Vec<usize>>;

/// Greedy graph coloring in reverse MCS order.
///
/// Colors VRegs with the smallest available color not used by any
/// already-colored neighbor, except where a [`ColorHints`] entry names a VReg
/// whose colour is still legal here. Respects `pre_coloring` constraints.
pub fn greedy_color(
    graph: &InterferenceGraph,
    ordering: &[usize],
    pre_coloring: &BTreeMap<usize, u32>,
    hints: &ColorHints,
) -> ColoringResult {
    let n = graph.num_vregs;
    let mut colors: Vec<Option<u32>> = vec![None; n];

    // Apply pre-colorings first.
    for (&vreg, &color) in pre_coloring {
        if vreg < n {
            colors[vreg] = Some(color);
        }
    }
    check_precolorings(graph, pre_coloring, n);

    // Color in reverse MCS order (gives optimal coloring on chordal graphs).
    for &v in ordering.iter().rev() {
        if colors[v].is_some() {
            // Already pre-colored; skip.
            continue;
        }

        // Collect colors used by already-colored neighbors.
        let mut forbidden: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
        for neighbor in &graph.adj[v] {
            if let Some(c) = colors[neighbor] {
                forbidden.insert(c);
            }
        }

        // A hint first, where one is legal here: taking it removes a copy, and
        // it can never need a colour beyond those already handed out, since the
        // hinted VReg is holding one.
        let hinted = hints.get(&v).and_then(|prefs| {
            prefs
                .iter()
                .filter_map(|&u| colors.get(u).copied().flatten())
                .find(|c| !forbidden.contains(c))
        });

        // Otherwise the smallest non-forbidden color.
        colors[v] = Some(hinted.unwrap_or_else(|| {
            let mut color = 0u32;
            while forbidden.contains(&color) {
                color += 1;
            }
            color
        }));
    }

    let colors: Vec<u32> = colors
        .into_iter()
        .enumerate()
        .map(|(v, color)| {
            // Any color does for a node nothing interferes with.
            assert!(
                color.is_some() || graph.adj[v].is_empty(),
                "v{v} interferes with others and is missing from the ordering"
            );
            color.unwrap_or(0)
        })
        .collect();
    let chromatic_number = colors.iter().max().map_or(0, |&highest| highest + 1);

    ColoringResult {
        colors,
        chromatic_number,
    }
}

// ── Colours and registers ────────────────────────────────────────────────────

/// What decides which registers a function's values may have, and in what order.
#[derive(Debug, Clone, Copy)]
pub struct RegisterFile {
    /// RBP is taken by the frame pointer.
    pub frame_pointer: bool,
    /// The function and what it calls may use SSE registers.
    pub sse: bool,
    /// The convention the function was called by.
    pub conv: CallConv,
}

impl RegisterFile {
    /// The registers of `class` an allocator may hand out.
    ///
    /// Caller-saved registers come first, since the function need not save them. RBP
    /// comes last, and only where it is not the frame pointer. No value ever sits in
    /// EFLAGS as in a register an instruction names, so `Flags` has none, nor in the
    /// scratch register.
    pub fn allocatable(self, class: RegClass) -> Vec<Reg> {
        let first = self.conv.caller_saved().of_class(class);
        let mut then = self.conv.callee_saved().of_class(class);
        then.remove(Reg::RBP);
        let rbp = (class == RegClass::GPR && !self.frame_pointer).then_some(Reg::RBP);
        let all = first.iter().chain(then.iter()).chain(rbp);
        all.filter(|&reg| reg != SCRATCH_GPR).collect()
    }

    /// The register each colour stands for: [`Self::allocatable`], which `BLITZ_STRESS`
    /// shuffles.
    pub fn colour_order(self, class: RegClass) -> Vec<Reg> {
        let mut order = self.allocatable(class);
        if stress::choice(Part::Regs, 0).is_some_and(|r| r.is_multiple_of(2)) {
            order.sort_by_key(|&reg| stress::choice(Part::Regs, 16 + reg as u64));
        }
        order
    }
}

/// How many values of `class` can be live at once.
///
/// One for `Flags`: a second comparison overwrites the first one's result.
pub fn available_colors(class: RegClass, uses_frame_pointer: bool) -> u32 {
    match class {
        RegClass::GPR if uses_frame_pointer => 13,
        RegClass::GPR => 14,
        RegClass::XMM => 16,
        RegClass::Flags => 1,
    }
}

/// How many values of `class` the passes in front of the allocator plan for:
/// [`available_colors`], which `BLITZ_STRESS` moves. Too few makes them split what would
/// have fitted, and too many leaves the excess to the allocator's own spilling.
pub fn planned_colors(class: RegClass, uses_frame_pointer: bool) -> u32 {
    let real = available_colors(class, uses_frame_pointer);
    match stress::choice(Part::Regs, 1 + class as u64) {
        Some(r) if class != RegClass::Flags => real - 7 + (r % 10) as u32,
        _ => real,
    }
}

/// The same where one jump or call reads all the values at once. The allocator's spilling
/// cannot relieve such a point, so a plan `BLITZ_STRESS` raised does not count there.
pub fn colors_at_once(class: RegClass, uses_frame_pointer: bool) -> u32 {
    let real = available_colors(class, uses_frame_pointer);
    planned_colors(class, uses_frame_pointer).min(real)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_graph(n: usize, edges: &[(usize, usize)]) -> InterferenceGraph {
        let mut g = InterferenceGraph::new(n, &BTreeMap::new());
        for &(a, b) in edges {
            g.add_edge(a, b);
        }
        g
    }

    // No interference -> each gets color 0.
    #[test]
    fn no_interference_all_color_zero() {
        let graph = make_graph(4, &[]);
        let ordering = mcs_ordering(&graph);
        let result = greedy_color(&graph, &ordering, &BTreeMap::new(), &BTreeMap::new());

        for c in &result.colors {
            assert_eq!(*c, 0, "all isolated nodes should get color 0");
        }
        assert_eq!(result.chromatic_number, 1);
    }

    // Chain of interferences -> 2 colors.
    // v0 -- v1 -- v2: need 2 colors (alternating).
    #[test]
    fn chain_two_colors() {
        let graph = make_graph(3, &[(0, 1), (1, 2)]);
        let ordering = mcs_ordering(&graph);
        let result = greedy_color(&graph, &ordering, &BTreeMap::new(), &BTreeMap::new());

        // Adjacent nodes must have different colors.
        assert_ne!(result.colors[0], result.colors[1]);
        assert_ne!(result.colors[1], result.colors[2]);
        // Chain is 2-colorable.
        assert!(result.chromatic_number <= 2, "chain needs at most 2 colors");
    }

    // Clique of size 4 -> 4 colors.
    #[test]
    fn clique_four_colors() {
        let edges = &[(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
        let graph = make_graph(4, edges);
        let ordering = mcs_ordering(&graph);
        let result = greedy_color(&graph, &ordering, &BTreeMap::new(), &BTreeMap::new());

        // All nodes in a clique must have distinct colors.
        let c: Vec<u32> = result.colors.clone();
        let mut unique = c;
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), 4, "K4 needs exactly 4 colors");
        assert_eq!(result.chromatic_number, 4);
    }

    // Pre-coloring: first parameter gets RDI (color fixed).
    #[test]
    fn pre_coloring_respected() {
        // Two nodes with no interference; v0 pre-colored to color 5.
        let graph = make_graph(2, &[]);
        let ordering = mcs_ordering(&graph);
        let mut pre = BTreeMap::new();
        pre.insert(0usize, 5u32); // v0 -> color 5
        let result = greedy_color(&graph, &ordering, &pre, &BTreeMap::new());

        assert_eq!(result.colors[0], 5, "pre-coloring must be respected");
    }

    // Pre-coloring with interference: neighbors of pre-colored node avoid that color.
    #[test]
    fn pre_coloring_propagates() {
        // v0 -- v1; v0 pre-colored to color 0.
        let graph = make_graph(2, &[(0, 1)]);
        let ordering = mcs_ordering(&graph);
        let mut pre = BTreeMap::new();
        pre.insert(0usize, 0u32);
        let result = greedy_color(&graph, &ordering, &pre, &BTreeMap::new());

        assert_eq!(result.colors[0], 0);
        assert_ne!(result.colors[1], 0, "v1 must not use same color as v0");
    }

    fn every_register_file() -> impl Iterator<Item = RegisterFile> {
        let interrupt = CallConv::Interrupt { error_code: false };
        [CallConv::SysV, CallConv::Win64, interrupt]
            .into_iter()
            .flat_map(|conv| {
                [true, false].map(|frame_pointer| RegisterFile {
                    frame_pointer,
                    sse: true,
                    conv,
                })
            })
    }

    #[test]
    fn every_colour_has_a_register() {
        for file in every_register_file() {
            for class in [RegClass::GPR, RegClass::XMM] {
                let order = file.allocatable(class);
                let colours = available_colors(class, file.frame_pointer);
                assert_eq!(order.len(), colours as usize, "{file:?}");
                let fits = |r: &Reg| r.reg_class() == class && *r != Reg::RSP;
                assert!(order.iter().all(fits), "{file:?}");
            }
        }
    }

    #[test]
    fn rbp_is_the_last_choice_and_never_the_frame_pointer() {
        for file in every_register_file() {
            let order = file.allocatable(RegClass::GPR);
            if file.frame_pointer {
                assert!(!order.contains(&Reg::RBP));
            } else {
                assert_eq!(order.last(), Some(&Reg::RBP));
            }
        }
    }

    /// Lowering uses it for the three-address fixup, for 64-bit constants and to break
    /// cycles of copies.
    #[test]
    fn scratch_register_is_never_allocatable() {
        for file in every_register_file() {
            assert!(!file.allocatable(RegClass::GPR).contains(&SCRATCH_GPR));
        }
    }
}
