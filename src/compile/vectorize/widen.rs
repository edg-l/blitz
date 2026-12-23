//! Lanes computed at twice their width and packed again.
//!
//! `out[i] = (a[i] * w + b[i] * v) >> 8` stores a byte that a byte lane cannot compute:
//! the shift brings down bits from above it. Only the bits the store keeps matter, here 8
//! to 15 of the sum, and they depend on no higher ones. So the sum is computed in 16-bit
//! lanes, whatever type the program gives it: two vectors hold what one vector of bytes
//! holds, and [`VecOp::Pack`] makes one of them again.

use crate::egraph::EGraph;
use crate::ir::op::{ClassId, Op, PureOp};
use crate::ir::vector::{Lanes, VecOp};

use crate::compile::indvar::{is_invariant, single_node};

use super::translate::Translator;

/// The low and the high half of the lanes, each at twice the width.
pub(super) type WidePair = [ClassId; 2];

/// The lanes twice as wide as `lanes`, where [`VecOp::Pack`] narrows them back.
fn twice(lanes: Lanes) -> Option<Lanes> {
    match lanes {
        Lanes::I8x16 => Some(Lanes::I16x8),
        Lanes::I16x8 => Some(Lanes::I32x4),
        Lanes::I32x4 | Lanes::I64x2 => None,
    }
}

impl Translator<'_> {
    /// The low bits of `c >> by`, a lane of them, for a shift by no more than a lane.
    pub(super) fn narrowed(&mut self, egraph: &mut EGraph, c: ClassId, by: u32) -> Option<ClassId> {
        let bits = self.lanes.lane_bits();
        let wide = twice(self.lanes)?;
        if by > bits || egraph.class(c).ty.bit_width() < by + bits {
            return None;
        }
        let halves = self.wide(egraph, c)?;
        // `Pack` saturates, so each lane is made to fit what it packs to: unsigned
        // for bytes, signed for 16-bit lanes.
        let up = (bits - by) as u8;
        let halves = halves.map(|v| {
            if wide == Lanes::I16x8 && by == 0 {
                let low = Self::vec(egraph, VecOp::Const(wide.splat_bits(0xFF)), &[]);
                return Self::vec(egraph, VecOp::And, &[v, low]);
            }
            let v = if up == 0 {
                v
            } else {
                Self::vec(egraph, VecOp::Shl(wide, up), &[v])
            };
            let down = match wide {
                Lanes::I16x8 => VecOp::Shr(wide, bits as u8),
                _ => VecOp::Sar(wide, bits as u8),
            };
            Self::vec(egraph, down, &[v])
        });
        self.widened = true;
        Some(Self::vec(egraph, VecOp::Pack(wide), &halves))
    }

    /// The low bits of `c`, twice a lane of them, for each lane. `None` where `c` holds
    /// something they cannot be computed from.
    fn wide(&mut self, egraph: &mut EGraph, c: ClassId) -> Option<WidePair> {
        let c = self.joins.resolve(egraph, c);
        if let Some(&done) = self.wide_memo.get(&c) {
            return done;
        }
        let result = self.translate_wide(egraph, c);
        self.wide_memo.insert(c, result);
        result
    }

    fn translate_wide(&mut self, egraph: &mut EGraph, c: ClassId) -> Option<WidePair> {
        let wide = twice(self.lanes)?;
        let ty = egraph.class(c).ty.clone();
        // The counter's vector holds a lane's worth of its bits and no more.
        if !ty.is_integer() || ty.bit_width() < wide.lane_bits() || c == self.counter {
            return None;
        }
        if let Some((k, _)) = egraph.get_constant(c) {
            return Some([Self::vec(egraph, VecOp::Const(wide.splat_bits(k)), &[]); 2]);
        }
        if self.uniform.contains(&c)
            || is_invariant(
                egraph,
                c,
                self.param_steps,
                self.loop_defined,
                &mut self.invariant_cache,
            )
        {
            let scalar = self.scalar(egraph, c)?;
            return Some([Self::vec(egraph, VecOp::Splat(wide), &[scalar]); 2]);
        }

        let node = single_node(egraph, c)?.clone();
        let binary = match node.op {
            Op::Pure(PureOp::Add) => Some(VecOp::Add(wide)),
            Op::Pure(PureOp::Sub) => Some(VecOp::Sub(wide)),
            Op::Pure(PureOp::Mul) => Some(VecOp::Mul(wide)),
            Op::Pure(PureOp::And) => Some(VecOp::And),
            Op::Pure(PureOp::Or) => Some(VecOp::Or),
            Op::Pure(PureOp::Xor) => Some(VecOp::Xor),
            _ => None,
        };
        if let Some(op) = binary {
            let a = self.wide(egraph, node.children[0])?;
            let b = self.wide(egraph, node.children[1])?;
            return Some([0, 1].map(|half| Self::vec(egraph, op.clone(), &[a[half], b[half]])));
        }
        match node.op {
            Op::Pure(PureOp::Shl | PureOp::Shr | PureOp::Sar) => {
                self.wide_shift(egraph, &node.op, node.children[0], node.children[1])
            }
            Op::Pure(PureOp::Trunc(_)) => self.wide(egraph, node.children[0]),
            Op::Pure(PureOp::Sext(_) | PureOp::Zext(_)) => {
                let from = node.children[0];
                if egraph.class(from).ty != self.lanes.lane_type() {
                    return self.wide(egraph, from);
                }
                let v = self.of(egraph, from)?;
                let signed = matches!(node.op, Op::Pure(PureOp::Sext(_)));
                Some(self.extended(egraph, v, wide, signed))
            }
            _ => None,
        }
    }

    /// A shift by a constant in wide lanes. One to the right needs every bit above the
    /// lane: the value is exactly as wide, or known to fit.
    fn wide_shift(
        &mut self,
        egraph: &mut EGraph,
        op: &Op,
        value: ClassId,
        by: ClassId,
    ) -> Option<WidePair> {
        let wide = twice(self.lanes)?;
        let (by, _) = egraph.get_constant(by)?;
        let by = u8::try_from(by)
            .ok()
            .filter(|&n| u32::from(n) < wide.lane_bits())?;
        let exact = egraph.class(value).ty == wide.lane_type();
        let fits = egraph.upper_bound(value) < 1 << wide.lane_bits();
        let op = match op {
            Op::Pure(PureOp::Shl) => VecOp::Shl(wide, by),
            Op::Pure(PureOp::Sar) if exact => VecOp::Sar(wide, by),
            _ if exact || fits => VecOp::Shr(wide, by),
            _ => return None,
        };
        let v = self.wide(egraph, value)?;
        Some(v.map(|half| {
            if by == 0 {
                half
            } else {
                Self::vec(egraph, op.clone(), &[half])
            }
        }))
    }

    /// The lanes of `v` extended: interleaved with zeros, or with themselves and shifted
    /// down over the copy.
    fn extended(&self, egraph: &mut EGraph, v: ClassId, wide: Lanes, signed: bool) -> WidePair {
        let above = if signed {
            v
        } else {
            Self::vec(egraph, VecOp::Const(0), &[])
        };
        [
            VecOp::InterleaveLow(self.lanes),
            VecOp::InterleaveHigh(self.lanes),
        ]
        .map(|half| {
            let half = Self::vec(egraph, half, &[v, above]);
            if signed {
                let copy = self.lanes.lane_bits() as u8;
                Self::vec(egraph, VecOp::Sar(wide, copy), &[half])
            } else {
                half
            }
        })
    }
}
