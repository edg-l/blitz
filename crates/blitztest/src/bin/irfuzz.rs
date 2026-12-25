//! Compiles random IR with the interpreter checking every pass and rule.
//!
//! Usage: irfuzz <first seed> <count> [<directory for findings>]
//!        irfuzz bytes <first seed> <count> [<directory for findings>]
//!
//! With `bytes` a function is a few integer operations on two 8-bit parameters,
//! and is judged on all 65536 pairs of them: a rule that is wrong for one value
//! in the type is caught whichever value that is. The machine code of both levels
//! is then run on the same pairs and held against the interpreter, which is the
//! only run narrow arithmetic gets: C widens to `int` before it computes.
//!
//! The C generators reach the IR a C frontend makes of defined programs. This
//! builds functions straight from `FunctionBuilder`, so it reaches the rest: every
//! width, constants at the ends of each, and the idioms the rewrite rules look for.
//! `BLITZ_VERIFY=run` is what judges them (`blitzgen::compile::interp`), and is
//! switched on here.
//!
//! A function is a list of steps, and each step names its operands by a number
//! resolved against the values that exist when it is built. So any step can be
//! dropped and what is left still builds, which is how a finding is reduced.
//!
//! Exit code: 0 when nothing was found, 1 otherwise.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Mutex;

use std::process::Command;

use blitzgen::compile::{CompileOptions, byte_results, compile, compile_module};
use blitzgen::ir::builder::{FunctionBuilder, Value};
use blitzgen::ir::condcode::CondCode;
use blitzgen::ir::effectful::EffectfulOp;
use blitzgen::ir::function::Function;
use blitzgen::ir::op::{Arith, ClassId};
use blitzgen::ir::types::Type;
use blitzgen::ir::vector::{Lanes, VecOp};

const INTS: [Type; 4] = [Type::I8, Type::I16, Type::I32, Type::I64];
const CONDITIONS: [CondCode; 10] = [
    CondCode::Eq,
    CondCode::Ne,
    CondCode::Slt,
    CondCode::Sle,
    CondCode::Sgt,
    CondCode::Sge,
    CondCode::Ult,
    CondCode::Ule,
    CondCode::Ugt,
    CondCode::Uge,
];
const FLOAT_CONDITIONS: [CondCode; 6] = [
    CondCode::OrdEq,
    CondCode::UnordNe,
    CondCode::Ugt,
    CondCode::Uge,
    CondCode::Parity,
    CondCode::NotParity,
];

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // SplitMix64.
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// Functions linked into one program. The interpreter's answers for one take
/// half a megabyte.
const NATIVE_BATCH: usize = 50;

#[derive(Clone, Copy, Debug)]
struct Step {
    kind: u64,
    ty: u64,
    args: [u64; 4],
}

fn steps(seed: u64) -> Vec<Step> {
    let mut rng = Rng(seed);
    let n = 3 + rng.next() % 22;
    // Half the functions are made of a few kinds of step only, many of each.
    let few: Vec<u64> = (0..2 + rng.next() % 6).map(|_| rng.next()).collect();
    let kind = |rng: &mut Rng| match seed % 2 {
        0 => rng.next(),
        _ => few[(rng.next() % few.len() as u64) as usize],
    };
    (0..n)
        .map(|_| Step {
            kind: kind(&mut rng),
            ty: rng.next(),
            args: [rng.next(), rng.next(), rng.next(), rng.next()],
        })
        .collect()
}

struct Gen {
    b: FunctionBuilder,
    /// Every value so far that dominates the point being built.
    pool: Vec<(Type, Value)>,
    pointers: [Value; 2],
    stored: i64,
    /// Whether the function is one of `bytes`: no memory, no control flow.
    bytes: bool,
}

impl Gen {
    /// A constant that sits at an edge of `ty` as often as not.
    fn constant(&mut self, pick: u64, ty: &Type) -> Value {
        let w = ty.bit_width();
        let one_bit = 1i64.wrapping_shl((pick >> 8) as u32 % w);
        let v = match pick % 10 {
            0 => 0,
            1 => 1,
            2 => -1,
            3 => 1i64 << (w - 1),
            4 => (1i64 << (w - 1)).wrapping_sub(1),
            5 => one_bit,
            6 => !one_bit,
            7 => one_bit.wrapping_sub(1),
            8 => (pick >> 8) as i64 % 130,
            _ => (pick >> 8) as i64,
        };
        let up = 64 - w;
        self.b.iconst(v.wrapping_shl(up) >> up, ty.clone())
    }

    /// A value of type `ty`, a recent one more often than not.
    fn value(&mut self, pick: u64, ty: &Type) -> Value {
        let of_type: Vec<Value> = self
            .pool
            .iter()
            .filter(|(t, _)| t == ty)
            .map(|(_, v)| *v)
            .collect();
        let n = of_type.len() as u64;
        if n == 0 || (pick.is_multiple_of(5) && ty.is_integer()) {
            return match ty {
                Type::F64 => self.b.fconst((pick >> 8) as i32 as f64 / 4.0),
                Type::V128 => self
                    .b
                    .vec(VecOp::Const((pick as u128) << 60 | pick as u128), &[]),
                _ => self.constant(pick >> 3, ty),
            };
        }
        let back = (pick >> 8) % if pick & 128 == 0 { n.min(3) } else { n };
        of_type[(n - 1 - back) as usize]
    }

    fn keep(&mut self, ty: &Type, v: Value) {
        self.pool.push((ty.clone(), v));
    }

    /// An address inside what a parameter points at: a small offset, and a
    /// small index when `pick` asks for one.
    fn address(&mut self, pick: u64) -> Value {
        let base = self.pointers[(pick & 1) as usize];
        let base = self.b.offset(base, (pick >> 1) as i64 % 64);
        if pick >> 8 & 1 == 0 {
            return base;
        }
        let i = self.value(pick >> 9, &Type::I32);
        let mask = self.b.iconst(31, Type::I32);
        let i = self.b.and(i, mask);
        let i = self.b.zext(i, Type::I64);
        self.b.elem_addr(base, i, 1 << (pick >> 40 & 3))
    }

    /// A conversion, comparison or arithmetic over doubles.
    fn float(&mut self, s: &Step) {
        let [p, q, r, t] = s.args;
        let to = [Type::I32, Type::I64][(q & 1) as usize].clone();
        let v = match r % 6 {
            0 => {
                let from = [Type::I32, Type::I64][(t & 1) as usize].clone();
                let a = self.value(p, &from);
                self.b.int_to_float(a, Type::F64)
            }
            1 => {
                let a = self.value(p, &Type::F64);
                let v = self.b.float_to_int(a, to.clone());
                return self.keep(&to, v);
            }
            2 => {
                let (a, b) = (self.value(p, &Type::F64), self.value(q, &Type::F64));
                let cc = FLOAT_CONDITIONS[(t % 6) as usize];
                let flags = self.b.fcmp(cc, a, b);
                let (x, y) = (self.value(t >> 3, &to), self.value(t >> 9, &to));
                let v = self.b.select(cc, flags, x, y);
                return self.keep(&to, v);
            }
            k => {
                let (a, b) = (self.value(p, &Type::F64), self.value(q, &Type::F64));
                match k {
                    3 => self.b.fadd(a, b),
                    4 => self.b.fsub(a, b),
                    _ => self.b.fmul(a, b),
                }
            }
        };
        self.keep(&Type::F64, v);
    }

    /// One address read twice with something in between that may or may not have
    /// written it.
    fn reread(&mut self, s: &Step, ty: &Type) {
        let [p, q, r, t] = s.args;
        let at = self.address(p);
        let v = self.value(q, ty);
        if r & 2 == 0 {
            self.b.store(at, v);
        } else {
            let v = self.b.load(at, ty.clone());
            self.keep(ty, v);
        }
        let other = INTS[(t % 4) as usize].clone();
        match r >> 2 & 3 {
            0 => {
                self.b.call("callee", &[at], &[]);
            }
            1 => {
                let near = self.b.offset(at, (t >> 2) as i64 % 9 - 4);
                let v = self.value(t >> 8, &other);
                self.b.store(near, v);
            }
            2 => {
                let elsewhere = self.address(t >> 2);
                let v = self.value(q >> 9, &other);
                self.b.store(elsewhere, v);
            }
            _ => {}
        }
        let v = self.b.load(at, ty.clone());
        self.keep(ty, v);
    }

    fn step(&mut self, s: &Step) {
        let mut s = *s;
        if self.bytes {
            // Integer operations, and four in five of them on bytes.
            s.kind = match s.kind >> 32 & 7 {
                0..=5 => s.kind % 26,
                6 => 37 + s.kind % 3,
                _ => 46,
            };
            if s.ty >> 8 & 15 < 13 {
                s.ty = 0;
            }
        }
        let s = &s;
        let ty = INTS[(s.ty % 4) as usize].clone();
        let w = ty.bit_width() as u64;
        let [p, q, r, t] = s.args;
        match s.kind % 50 {
            k @ 0..=9 => {
                let (a, b) = (self.value(p, &ty), self.value(q, &ty));
                let v = match k {
                    0 | 1 => self.b.add(a, b),
                    2 | 3 => self.b.sub(a, b),
                    4 => self.b.mul(a, b),
                    5 | 6 => self.b.and(a, b),
                    7 => self.b.or(a, b),
                    _ => self.b.xor(a, b),
                };
                self.keep(&ty, v);
            }
            k @ 10..=13 => {
                let a = self.value(p, &ty);
                let by = if q & 3 == 0 {
                    let by = self.value(q >> 2, &ty);
                    let mask = self.b.iconst(w as i64 - 1, ty.clone());
                    self.b.and(by, mask)
                } else {
                    // One in sixteen is out of range. Its result is undefined, and
                    // compiling it still has to work.
                    let by = if q >> 40 & 15 == 0 {
                        w + (q >> 2) % 70
                    } else {
                        (q >> 2) % w
                    };
                    self.b.iconst(by as i64, ty.clone())
                };
                let v = match k {
                    10 | 13 => self.b.shl(a, by),
                    11 => self.b.shr(a, by),
                    _ => self.b.sar(a, by),
                };
                self.keep(&ty, v);
            }
            14 | 15 => {
                let (a, b) = (self.value(p, &ty), self.value(q, &ty));
                let v = match r % 4 {
                    0 => self.b.udiv(a, b),
                    1 => self.b.sdiv(a, b),
                    2 => self.b.urem(a, b),
                    _ => self.b.srem(a, b),
                };
                self.keep(&ty, v);
            }
            16..=18 => {
                let to = INTS[(q % 4) as usize].clone();
                let a = self.value(p, &ty);
                let v = match to.bit_width().cmp(&ty.bit_width()) {
                    std::cmp::Ordering::Less => self.b.trunc(a, to.clone()),
                    std::cmp::Ordering::Equal => return,
                    std::cmp::Ordering::Greater if r & 1 == 0 => self.b.sext(a, to.clone()),
                    std::cmp::Ordering::Greater => self.b.zext(a, to.clone()),
                };
                self.keep(&to, v);
            }
            19..=23 => {
                let to = INTS[(t % 4) as usize].clone();
                let (a, b) = (self.value(p, &ty), self.value(q, &ty));
                let cc = CONDITIONS[(r % 10) as usize];
                let flags = self.b.icmp(cc, a, b);
                let (x, y) = match r >> 8 & 3 {
                    0 => (self.b.iconst(1, to.clone()), self.b.iconst(0, to.clone())),
                    1 => (self.b.iconst(-1, to.clone()), self.b.iconst(0, to.clone())),
                    _ => (self.value(r >> 12, &to), self.value(t >> 2, &to)),
                };
                let v = self.b.select(cc, flags, x, y);
                self.keep(&to, v);
            }
            24 => {
                // A rotate, or a double shift when the operands differ.
                let (a, b) = (self.value(p, &ty), self.value(q, &ty));
                let b = if r & 1 == 0 { a } else { b };
                let k = 1 + (r >> 1) % (w - 1);
                let left = self.b.iconst(k as i64, ty.clone());
                let right = self.b.iconst((w - k) as i64, ty.clone());
                let (hi, lo) = (self.b.shl(a, left), self.b.shr(b, right));
                let v = self.b.or(hi, lo);
                self.keep(&ty, v);
            }
            25 => {
                // Set, clear or flip one bit.
                let (a, n) = (self.value(p, &ty), self.value(q, &ty));
                let mask = self.b.iconst(w as i64 - 1, ty.clone());
                let n = self.b.and(n, mask);
                let one = self.b.iconst(1, ty.clone());
                let bit = self.b.shl(one, n);
                let ones = self.b.iconst(-1, ty.clone());
                let v = match r % 3 {
                    0 => self.b.or(a, bit),
                    1 => self.b.xor(a, bit),
                    _ => {
                        let not = self.b.xor(bit, ones);
                        self.b.and(a, not)
                    }
                };
                self.keep(&ty, v);
            }
            26 | 27 => self.float(s),
            28 | 29 => self.vector(s),
            30 | 31 => {
                let at = self.address(p);
                let v = self.b.load(at, ty.clone());
                self.keep(&ty, v);
            }
            32 => {
                let at = self.address(p);
                let v = self.value(q, &ty);
                self.b.store(at, v);
            }
            33 if r & 1 == 0 => self.reread(s, &ty),
            33 => {
                let a = self.value(p, &Type::I64);
                let b = self.value(q, &ty);
                let v = self.b.call("callee", &[a, b], std::slice::from_ref(&ty))[0];
                self.keep(&ty, v);
            }
            34..=36 => self.diamond(s, &ty),
            37..=39 => self.idiom(s, &ty),
            40..=45 => self.count(s, &ty),
            46 | 47 => self.overflow_or_rotate(s, &ty),
            48 => self.bits(s),
            _ => self.wide(s),
        }
    }

    /// An operation with a reader of its flags, or a rotate by a value.
    fn overflow_or_rotate(&mut self, s: &Step, ty: &Type) {
        let [p, q, r, t] = s.args;
        let a = self.value(p, ty);
        if r & 3 == 0 {
            let by = self.value(q, ty);
            let v = match r & 4 {
                0 => self.b.rotate_left(a, by),
                _ => self.b.rotate_right(a, by),
            };
            return self.keep(ty, v);
        }
        let b = self.value(q, ty);
        let op = [Arith::Add, Arith::Sub, Arith::Mul][(r >> 4) as usize % 3];
        let (v, flags, lost) = self.b.overflowing(op, r >> 8 & 1 == 0, a, b);
        // Something may come between the flags and what reads them.
        let x = match t & 1 {
            0 => self.b.xor(v, a),
            _ => self.b.iconst(1, ty.clone()),
        };
        let y = self.value(t >> 1, ty);
        let picked = self.b.select(lost, flags, x, y);
        self.keep(ty, v);
        self.keep(ty, picked);
    }

    /// A count of bits, a scan of a value with a bit set, or the bytes in the other order.
    fn bits(&mut self, s: &Step) {
        let [p, q, r, _] = s.args;
        let ty = [Type::I32, Type::I64][(q & 1) as usize].clone();
        let a = self.value(p, &ty);
        let v = match r % 4 {
            0 => self.b.count_ones(a),
            1 => self.b.byte_swap(a),
            k => {
                let bit = self.b.iconst(1 << (r >> 8 & 15), ty.clone());
                let some = self.b.or(a, bit);
                if k == 2 {
                    self.b.lowest_bit(some)
                } else {
                    self.b.highest_bit(some)
                }
            }
        };
        self.keep(&ty, v);
    }

    /// Arithmetic on two registers.
    fn wide(&mut self, s: &Step) {
        let [p, q, r, t] = s.args;
        let [a, b, c, d] = [p, q, p >> 20, q >> 20].map(|pick| self.value(pick, &Type::I64));
        let halves = match r % 4 {
            0 => self.b.add_wide([a, c], [b, d]),
            1 => self.b.sub_wide([a, c], [b, d]),
            k => self.b.mul_wide(k == 2, a, b),
        };
        // Now and then one half is not used.
        for (i, half) in halves.into_iter().enumerate() {
            if t & 7 != i as u64 {
                self.keep(&Type::I64, half);
            }
        }
    }

    /// The shapes the rules look for that independent steps seldom line up.
    fn idiom(&mut self, s: &Step, ty: &Type) {
        let [p, q, r, t] = s.args;
        let w = ty.bit_width() as u64;
        let (a, b) = (self.value(p, ty), self.value(q, ty));
        let zero = self.b.iconst(0, ty.clone());
        let ones = self.b.iconst(-1, ty.clone());
        let v = match r % 13 {
            0 | 1 => {
                // ~a with a, or with ~b, or around a & b.
                let not_a = self.b.xor(a, ones);
                let not_b = self.b.xor(b, ones);
                match r >> 4 & 7 {
                    0 => self.b.and(a, not_a),
                    1 => self.b.or(not_a, a),
                    2 => self.b.and(not_a, not_b),
                    3 => self.b.or(not_a, not_b),
                    4 => self.b.xor(not_a, ones),
                    5 => self.b.add(not_a, a),
                    k => {
                        let both = if k == 6 {
                            self.b.and(a, b)
                        } else {
                            self.b.or(a, b)
                        };
                        self.b.xor(both, ones)
                    }
                }
            }
            2 => {
                let inner = match r >> 4 & 3 {
                    0 => self.b.add(a, b),
                    1 => self.b.sub(a, b),
                    2 => a,
                    _ => self.b.mul(a, b),
                };
                let once = self.b.sub(zero, inner);
                if r >> 6 & 1 == 0 {
                    self.b.sub(zero, once)
                } else {
                    once
                }
            }
            3 => {
                let inner = if r >> 4 & 1 == 0 {
                    self.b.or(a, b)
                } else {
                    self.b.and(b, a)
                };
                if r >> 5 & 1 == 0 {
                    self.b.and(a, inner)
                } else {
                    self.b.or(inner, a)
                }
            }
            4 | 5 => {
                // Two shifts by constants, each of either kind.
                let mut v = a;
                for pick in [r >> 4, t] {
                    let by = self.b.iconst((pick >> 2) as i64 % w as i64, ty.clone());
                    v = match pick & 3 {
                        0 => self.b.shl(v, by),
                        1 => self.b.sar(v, by),
                        _ => self.b.shr(v, by),
                    };
                }
                v
            }
            6 | 7 => {
                // A comparison's 0 or 1 tested again, or negated to a mask.
                let cc = CONDITIONS[(t % 10) as usize];
                let flags = self.b.icmp(cc, a, b);
                let (one, other) = if r >> 4 & 1 == 0 { (1, 0) } else { (0, 1) };
                let one = self.b.iconst(one, ty.clone());
                let other = self.b.iconst(other, ty.clone());
                let bit = self.b.select(cc, flags, one, other);
                if r >> 5 & 1 == 0 {
                    self.b.sub(zero, bit)
                } else {
                    let again = CONDITIONS[(t >> 8) as usize % 10];
                    let against = if t >> 16 & 1 == 0 { zero } else { one };
                    let flags = self.b.icmp(again, bit, against);
                    let (x, y) = (self.value(t >> 20, ty), self.value(t >> 34, ty));
                    self.b.select(again, flags, x, y)
                }
            }
            8 | 9 => {
                // a - b or a + k against zero.
                let d = if r >> 4 & 1 == 0 {
                    self.b.sub(a, b)
                } else {
                    let k = self.constant(q, ty);
                    self.b.add(a, k)
                };
                let cc = CONDITIONS[(t % 10) as usize];
                let flags = self.b.icmp(cc, d, zero);
                let (x, y) = (self.value(t >> 20, ty), self.value(t >> 34, ty));
                self.b.select(cc, flags, x, y)
            }
            10 => {
                // x * k + x * m, and x * k with a k worth taking apart.
                let k = self.constant(r >> 4, ty);
                let m = self.constant(t, ty);
                let (left, right) = (self.b.mul(a, k), self.b.mul(a, m));
                if t >> 40 & 1 == 0 {
                    self.b.add(left, right)
                } else {
                    self.b.sub(left, right)
                }
            }
            11 => {
                // Out to a wider type and wider still, or back again.
                let mut v = a;
                let mut at = ty.clone();
                for pick in [r >> 4, r >> 12, r >> 20] {
                    let to = INTS[(pick % 4) as usize].clone();
                    v = match to.bit_width().cmp(&at.bit_width()) {
                        std::cmp::Ordering::Less => self.b.trunc(v, to.clone()),
                        std::cmp::Ordering::Equal => continue,
                        _ if pick & 16 == 0 => self.b.sext(v, to.clone()),
                        _ => self.b.zext(v, to.clone()),
                    };
                    at = to;
                }
                return self.keep(&at, v);
            }
            _ => {
                // Low bits cleared or kept by shifts or by a mask.
                let k = 1 + (r >> 4) % (w - 1);
                let by = self.b.iconst(k as i64, ty.clone());
                let shifted = if t & 1 == 0 {
                    self.b.shl(a, by)
                } else {
                    self.b.shr(a, by)
                };
                let k = self.constant(t >> 1, ty);
                self.b.and(shifted, k)
            }
        };
        self.keep(ty, v);
    }

    fn vector(&mut self, s: &Step) {
        let [p, q, r, t] = s.args;
        let lanes = Lanes::ALL[(s.ty % 4) as usize];
        let by = (t % lanes.lane_bits() as u64) as u8;
        let ty = lanes.lane_type();
        let (op, arity) = match r % 19 {
            0 => {
                let a = self.value(p, &ty);
                let op = match lanes {
                    Lanes::I32x4 | Lanes::I64x2 if t & 1 == 1 => VecOp::Insert0(lanes),
                    _ => VecOp::Splat(lanes),
                };
                let v = self.b.vec(op, &[a]);
                return self.keep(&Type::V128, v);
            }
            1 => {
                let a = self.value(p, &Type::V128);
                let v = self.b.vec(VecOp::Extract0(lanes), &[a]);
                return self.keep(&ty, v);
            }
            2 => {
                let at = self.address(p);
                let v = self.b.load(at, Type::V128);
                return self.keep(&Type::V128, v);
            }
            3 => {
                let at = self.address(p);
                let v = self.value(q, &Type::V128);
                return self.b.store(at, v);
            }
            4 => (VecOp::Add(lanes), 2),
            5 => (VecOp::Sub(lanes), 2),
            6 => (VecOp::And, 2),
            7 => (VecOp::Or, 2),
            8 => (VecOp::Xor, 2),
            9 if matches!(lanes, Lanes::I16x8 | Lanes::I32x4) => (VecOp::Mul(lanes), 2),
            14 => {
                // A product with the same constant in every lane.
                let lanes = [Lanes::I16x8, Lanes::I32x4][(s.ty >> 8 & 1) as usize];
                let a = self.value(p, &Type::V128);
                let k = self.constant(q, &lanes.lane_type());
                let k = self.b.vec(VecOp::Splat(lanes), &[k]);
                let v = self.b.vec(VecOp::Mul(lanes), &[a, k]);
                return self.keep(&Type::V128, v);
            }
            15 => {
                let (from, to) =
                    [(Type::F64, Type::I64), (Type::I64, Type::F64)][(t & 1) as usize].clone();
                let a = self.value(p, &from);
                let v = self.b.bitcast(a, to.clone());
                return self.keep(&to, v);
            }
            16 => (
                [
                    VecOp::SumBytes,
                    VecOp::SumWordPairs,
                    VecOp::MulEvenU32,
                    VecOp::Pack(Lanes::I16x8),
                    VecOp::Pack(Lanes::I32x4),
                ][(t % 5) as usize]
                    .clone(),
                [1, 1, 2, 2, 2][(t % 5) as usize],
            ),
            18 if lanes != Lanes::I64x2 => (
                [VecOp::Eq(lanes), VecOp::Gt(lanes), VecOp::AndNot][(t % 3) as usize].clone(),
                2,
            ),
            17 if matches!(lanes, Lanes::I32x4 | Lanes::I64x2) || t % 4 > 1 => (
                [
                    VecOp::Evens(lanes),
                    VecOp::Odds(lanes),
                    VecOp::InterleaveLow(lanes),
                    VecOp::InterleaveHigh(lanes),
                ][(t % 4) as usize]
                    .clone(),
                2,
            ),
            10 => (VecOp::Shl(lanes, by), 1),
            11 => (VecOp::Shr(lanes, by), 1),
            12 if matches!(lanes, Lanes::I16x8 | Lanes::I32x4) => (VecOp::Sar(lanes, by), 1),
            _ => (VecOp::Shuffle32(t as u8), 1),
        };
        let args = [self.value(p, &Type::V128), self.value(q, &Type::V128)];
        let v = self.b.vec(op, &args[..arity]);
        self.keep(&Type::V128, v);
    }

    /// `if (a cc b) x = ..., store; else x = ...`.
    fn diamond(&mut self, s: &Step, ty: &Type) {
        let [p, q, r, t] = s.args;
        let (a, b) = (self.value(p, ty), self.value(q, ty));
        let cc = CONDITIONS[(r % 10) as usize];
        let flags = self.b.icmp(cc, a, b);
        let (yes, no) = (self.b.create_block(), self.b.create_block());
        let (join, params) = self.b.create_block_with_params(std::slice::from_ref(ty));
        self.b.branch(flags, yes, no, &[], &[]);
        for (arm, pick) in [(yes, r >> 8), (no, t)] {
            self.b.set_block(arm);
            let (x, y) = (self.value(pick, ty), self.value(pick >> 20, ty));
            let v = match pick >> 5 & 3 {
                0 => self.b.add(x, y),
                1 => self.b.sub(x, y),
                _ => x,
            };
            if pick >> 7 & 3 == 0 {
                let at = self.address(pick >> 9);
                self.b.store(at, y);
            }
            self.b.jump(join, &[v]);
        }
        self.b.set_block(join);
        self.keep(ty, params[0]);
    }

    /// `for (i = start; i cc end; i += step) x = x op f(i)`, whose counter is
    /// 32 or 64 bits wide and whose start and end are any value.
    fn count(&mut self, s: &Step, ty: &Type) {
        let [p, q, r, t] = s.args;
        let wide = [Type::I32, Type::I64][(s.ty >> 8 & 1) as usize].clone();
        let mut bound = |pick: u64| {
            if pick & 1 == 0 {
                self.value(pick >> 1, &wide)
            } else if pick & 14 == 0 {
                // An end of the type, or near one.
                let k = self.constant(pick >> 4, &wide);
                let near = self.b.iconst((pick >> 40) as i64 % 5 - 2, wide.clone());
                self.b.add(k, near)
            } else {
                self.b.iconst((pick >> 1) as i64 % 40, wide.clone())
            }
        };
        let (start, end) = (bound(p), bound(q));
        let step = [1, 1, 1, 2, 3, -1, -1, -2][(r >> 4) as usize % 8];
        let cc = CONDITIONS[1 + (r % 9) as usize];
        let first = self.value(t, ty);

        let (header, h) = self.b.create_block_with_params(&[wide.clone(), ty.clone()]);
        let (body, after) = (self.b.create_block(), self.b.create_block());
        self.b.jump(header, &[start, first]);
        self.b.set_block(header);
        let flags = self.b.icmp(cc, h[0], end);
        self.b.branch(flags, body, after, &[], &[]);

        self.b.set_block(body);
        // The counter as an index: extended either way, masked only sometimes.
        let i = match (&wide, r >> 8 & 1) {
            (Type::I64, _) => h[0],
            (_, 0) => self.b.sext(h[0], Type::I64),
            _ => self.b.zext(h[0], Type::I64),
        };
        let size = ty.byte_size().expect("an integer has a size") as i64;
        let from = self.pointers[(r >> 9 & 1) as usize];
        let from = self.b.offset(from, (r >> 10) as i64 % 3 * size);
        let at = self.b.elem_addr(from, i, size);
        let read = match r >> 12 & 3 {
            0 if ty.bit_width() < wide.bit_width() => self.b.trunc(h[0], ty.clone()),
            1 if *ty != Type::I8 => {
                // An element narrower than the total it goes into.
                let narrow = INTS[(r >> 26) as usize % 3].clone();
                let size = narrow.byte_size().expect("an integer has a size") as i64;
                if narrow.bit_width() >= ty.bit_width() {
                    self.b.load(at, ty.clone())
                } else {
                    let at = self.b.elem_addr(from, i, size);
                    let v = self.b.load(at, narrow);
                    if r >> 28 & 1 == 0 {
                        self.b.zext(v, ty.clone())
                    } else {
                        self.b.sext(v, ty.clone())
                    }
                }
            }
            _ => self.b.load(at, ty.clone()),
        };
        let next = match r >> 14 & 7 {
            0..=2 => self.b.add(h[1], read),
            4 => self.b.xor(h[1], read),
            5 => self.b.sub(h[1], read),
            6 => {
                let f = self.b.icmp(CondCode::Sgt, read, h[1]);
                self.b.select(CondCode::Sgt, f, read, h[1])
            }
            _ => {
                let kept = 1 + (t >> 9) % (ty.bit_width() as u64 - 1);
                let k = self.b.iconst(((1u64 << kept) - 1) as i64, ty.clone());
                let sum = self.b.add(h[1], read);
                self.b.and(sum, k)
            }
        };
        if r >> 20 & 3 == 0 {
            let to = self.pointers[(r >> 22 & 1) as usize];
            let to = self.b.offset(to, (r >> 23) as i64 % 3 * size);
            let at = self.b.elem_addr(to, i, size);
            let k = self.value(t >> 3, ty);
            let v = self.b.add(read, k);
            self.b.store(at, v);
        }
        let k = self.b.iconst(step, wide.clone());
        let i = self.b.add(h[0], k);
        self.b.jump(header, &[i, next]);

        self.b.set_block(after);
        self.keep(ty, h[1]);
        self.keep(&wide, h[0]);
    }

    /// Store the newest values where the caller sees them.
    fn publish(&mut self) {
        let newest: Vec<Value> = self.pool.iter().rev().take(6).map(|(_, v)| *v).collect();
        for v in newest {
            let at = self.b.offset(self.pointers[0], 4096 + 16 * self.stored);
            self.stored += 1;
            self.b.store(at, v);
        }
    }
}

fn build(name: &str, steps: &[Step]) -> Function {
    if every_byte() {
        let b = FunctionBuilder::new(name, &[Type::I8, Type::I8], &[Type::I64]);
        let params = b.params().to_vec();
        let mut g = Gen {
            b,
            pool: params.iter().map(|&p| (Type::I8, p)).collect(),
            pointers: [params[0], params[1]],
            stored: 0,
            bytes: true,
        };
        for s in steps.iter().take(6) {
            g.step(s);
        }
        let (ty, v) = g.pool.last().expect("the parameters are values").clone();
        let v = if ty == Type::I64 {
            v
        } else {
            g.b.zext(v, Type::I64)
        };
        g.b.ret(Some(v));
        return g.b.finalize().expect("the generator builds well-formed IR");
    }
    let types = [
        Type::I64,
        Type::I64,
        Type::I32,
        Type::I32,
        Type::I64,
        Type::I16,
    ];
    let b = FunctionBuilder::new(name, &types, &[Type::I64]);
    let params = b.params().to_vec();
    let mut g = Gen {
        b,
        pool: types[2..]
            .iter()
            .cloned()
            .zip(params[2..].iter().copied())
            .collect(),
        pointers: [params[0], params[1]],
        stored: 0,
        bytes: false,
    };
    // The narrow type no parameter has, and the pointers used as addresses once,
    // so that the interpreter knows them for pointers.
    let byte = g.b.load(params[1], Type::I8);
    g.keep(&Type::I8, byte);
    for s in steps {
        g.step(s);
    }
    g.publish();
    let v = g.value(1, &Type::I64);
    g.b.ret(Some(v));
    g.b.finalize().expect("the generator builds well-formed IR")
}

/// The function before any pass has touched it: each value where it is first
/// used, then what each block does.
fn as_built(func: &Function) -> String {
    fn define(func: &Function, c: ClassId, seen: &mut Vec<ClassId>, out: &mut String) {
        if c == ClassId::NONE || seen.contains(&c) {
            return;
        }
        seen.push(c);
        let egraph = func.egraph.as_ref().expect("a built function has a graph");
        let class = egraph.class(c);
        for node in &class.nodes {
            for &child in &node.children {
                define(func, child, seen, out);
            }
        }
        for node in &class.nodes {
            let args: Vec<String> = node.children.iter().map(|c| format!("c{}", c.0)).collect();
            out.push_str(&format!(
                "    c{} = {:?} {}\n",
                c.0,
                node.op,
                args.join(", ")
            ));
        }
    }
    let mut seen = Vec::new();
    let mut out = String::new();
    for block in &func.blocks {
        out.push_str(&format!("  block{}:\n", block.id));
        for op in &block.ops {
            op.for_each_class_id(|c| define(func, c, &mut seen, &mut out));
            let text = match op {
                EffectfulOp::Load {
                    addr, ty, result, ..
                } => {
                    format!("c{} = load {ty:?} c{}", result.class().0, addr.class().0)
                }
                EffectfulOp::Store { addr, val, .. } => {
                    format!("store c{}, c{}", addr.class().0, val.class().0)
                }
                other => format!("{other:?}"),
            };
            out.push_str(&format!("    {text}\n"));
        }
    }
    out
}

fn every_byte() -> bool {
    std::env::args().nth(1).is_some_and(|a| a == "bytes")
}

static PANIC: Mutex<String> = Mutex::new(String::new());

/// Finds what is wrong with a function, if anything.
type Judge = dyn Fn(&[Step]) -> Option<String>;

/// The options of `-O<level>`, with what `BLITZ_PASSES` and `BLITZ_STRESS` change.
fn options(level: usize) -> CompileOptions {
    let mut opts = [CompileOptions::o0(), CompileOptions::o1()][level].clone();
    opts.apply_pass_overrides().expect("BLITZ_PASSES");
    opts
}

/// What goes wrong when `steps` is compiled, or `None`.
fn problem(steps: &[Step]) -> Option<String> {
    for (level, opts) in [("-O1", options(1)), ("-O0", options(0))] {
        let func = match catch_unwind(AssertUnwindSafe(|| build("f", steps))) {
            Ok(f) => f,
            Err(_) => return Some(format!("building: {}", PANIC.lock().unwrap())),
        };
        match catch_unwind(AssertUnwindSafe(|| compile(func, &opts, None))) {
            Ok(Ok(_)) => {}
            Ok(Err(e)) => return Some(format!("{level}: {} error: {}", e.phase, e.message)),
            Err(_) => return Some(format!("{level}: {}", PANIC.lock().unwrap())),
        }
    }
    None
}

/// Runs the machine code of every function on every pair of bytes. Prints the
/// number of each function that gives a wrong answer, and the first pair it is
/// wrong on.
///
/// The bits of an argument register above the byte hold rubbish, as the ABI
/// allows. A division trap is passed over: a division whose result goes unused
/// for some input still runs.
const DRIVER: &str = r#"
#include <setjmp.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
typedef unsigned long long u64;
typedef u64 (*Fn)(u64, u64);
extern Fn const functions[];
extern const int count;
static sigjmp_buf trapped;
static int current;
static void on_trap(int s) { siglongjmp(trapped, s); }
static void on_crash(int s) {
    printf("%d crashed with signal %d\n", current, s);
    fflush(stdout);
    _Exit(0);
}
int main(int argc, char **argv) {
    static u64 want[65536];
    static unsigned char defined[65536];
    FILE *in = fopen(argv[argc - 1], "rb");
    signal(SIGFPE, on_trap);
    signal(SIGSEGV, on_crash);
    signal(SIGILL, on_crash);
    for (current = 0; current < count; current++) {
        if (current % 2 == 0 && (fread(want, 8, 65536, in) != 65536
                                 || fread(defined, 1, 65536, in) != 65536)) return 2;
        for (volatile int i = 0; i < 65536; i++) {
            if (!defined[i] || sigsetjmp(trapped, 1)) continue;
            u64 got = functions[current](0xdeadbeefcafe5a00 | (i & 255), 0x5aa5f00dbead9700 | i >> 8);
            if (got == want[i]) continue;
            printf("%d on input (%d, %d) returns %#llx, not %#llx\n",
                   current, i & 255, i >> 8, got, want[i]);
            break;
        }
    }
    return 0;
}
"#;

/// Which of `cases` the machine code gets wrong, and how.
fn native_problems(cases: &[Vec<Step>]) -> Vec<(usize, String)> {
    let dir = std::env::temp_dir().join(format!("irfuzz-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("make a directory to link in");
    let path = |name: &str| dir.join(name);
    let mut table = String::from("typedef unsigned long long u64;\n");
    let mut wanted = Vec::new();
    for steps in cases {
        let results = byte_results(&build("f", steps));
        wanted.extend(results.iter().flat_map(|r| r.unwrap_or(0).to_le_bytes()));
        wanted.extend(results.iter().map(|r| u8::from(r.is_some())));
    }
    std::fs::write(path("want"), wanted).expect("write what the interpreter says");
    let mut names = Vec::new();
    for i in 0..cases.len() {
        for level in 0..2 {
            table.push_str(&format!("u64 f{i}_O{level}(u64, u64);\n"));
            names.push(format!("f{i}_O{level}"));
        }
    }
    table.push_str(&format!(
        "u64 (*const functions[])(u64, u64) = {{{}}};\nconst int count = {};\n",
        names.join(", "),
        names.len()
    ));
    std::fs::write(path("main.c"), format!("{DRIVER}\n{table}")).expect("write the driver");
    for (level, opts) in [options(0), options(1)].iter().enumerate() {
        let functions = cases
            .iter()
            .enumerate()
            .map(|(i, steps)| build(&format!("f{i}_O{level}"), steps))
            .collect();
        compile_module(functions, opts)
            .expect("each function compiled on its own")
            .write_to(&path(&format!("O{level}.o")))
            .expect("write the object");
    }
    let linked = Command::new("cc")
        .current_dir(&dir)
        .args(["-O1", "main.c", "O0.o", "O1.o", "-o", "run"])
        .output()
        .expect("run cc");
    assert!(
        linked.status.success(),
        "cc: {}",
        String::from_utf8_lossy(&linked.stderr)
    );
    let run = Command::new(path("run"))
        .arg(path("want"))
        .output()
        .expect("run the functions");
    std::fs::remove_dir_all(&dir).expect("remove the directory linked in");
    assert!(run.status.success(), "the driver failed: {}", run.status);
    String::from_utf8_lossy(&run.stdout)
        .lines()
        .map(|line| {
            let (n, what) = line.split_once(' ').expect("a number, then what is wrong");
            let n: usize = n.parse().expect("a number, then what is wrong");
            (n / 2, format!("-O{}: the machine code {what}", n % 2))
        })
        .collect()
}

/// What failed, without the values: two findings with one kind are one bug as
/// far as reducing is concerned.
fn kind(problem: &str) -> String {
    // A panic's first line is where it happened, its second what it says.
    let line = problem.lines().take(2).collect::<Vec<_>>().join(" ");
    let mut out = String::new();
    for word in line.split_whitespace().take(24) {
        if !word.contains(|c: char| c.is_ascii_digit()) || word.starts_with("-O") {
            out.push_str(word);
            out.push(' ');
        }
    }
    out
}

fn reduce(
    mut steps: Vec<Step>,
    wanted: &str,
    problem: impl Fn(&[Step]) -> Option<String>,
) -> Vec<Step> {
    let mut i = steps.len();
    while i > 0 {
        i -= 1;
        let mut fewer = steps.clone();
        fewer.remove(i);
        if problem(&fewer).is_some_and(|p| kind(&p) == wanted) {
            steps = fewer;
            i = steps.len().min(i + 1);
        }
    }
    steps
}

fn main() {
    let args: Vec<String> = std::env::args()
        .skip(1 + usize::from(every_byte()))
        .collect();
    let number = |i: usize| args.get(i).and_then(|a| a.parse::<u64>().ok());
    let (Some(first), Some(count)) = (number(0), number(1)) else {
        eprintln!("usage: irfuzz [bytes] <first seed> <count> [<directory for findings>]");
        std::process::exit(2);
    };
    // SAFETY: nothing else runs yet, so no thread reads the environment.
    unsafe {
        std::env::set_var("BLITZ_VERIFY", "run");
        if every_byte() {
            std::env::set_var("BLITZ_VERIFY_SEED", "bytes");
        } else if std::env::var_os("BLITZ_VERIFY_SEED").is_none() {
            std::env::set_var("BLITZ_VERIFY_SEED", first.to_string());
        }
    }
    std::panic::set_hook(Box::new(|info| {
        *PANIC.lock().unwrap() = info.to_string();
    }));
    let mut found = 0;
    let mut report = |seed: u64, whole: Vec<Step>, p: String, judge: &Judge| {
        found += 1;
        let mode = if every_byte() { "bytes" } else { "ir" };
        let small = reduce(whole, &kind(&p), judge);
        let p = judge(&small).unwrap_or(p);
        let ir = catch_unwind(|| as_built(&build("f", &small))).unwrap_or_default();
        let report = format!(
            "FAIL {mode} seed {seed}: {}\n{p}\n  input seed {}, BLITZ_STRESS={}, {} step(s)\n{ir}\n",
            kind(&p),
            std::env::var("BLITZ_VERIFY_SEED").unwrap_or_default(),
            std::env::var("BLITZ_STRESS").unwrap_or_default(),
            small.len()
        );
        match args.get(2) {
            Some(dir) => std::fs::write(format!("{dir}/{mode}{seed}.txt"), &report)
                .expect("write the finding"),
            None => print!("{report}"),
        }
    };
    let mut sound = Vec::new();
    for seed in first..first + count {
        let whole = steps(seed);
        match problem(&whole) {
            Some(p) => report(seed, whole, p, &problem),
            None => sound.push((seed, whole)),
        }
    }
    if every_byte() {
        for batch in sound.chunks(NATIVE_BATCH) {
            let cases: Vec<Vec<Step>> = batch.iter().map(|(_, s)| s.clone()).collect();
            let mut wrong = native_problems(&cases);
            wrong.dedup_by_key(|(case, _)| *case);
            for (case, p) in wrong {
                let (seed, whole) = batch[case].clone();
                report(seed, whole, p, &|steps| {
                    let alone = native_problems(std::slice::from_ref(&steps.to_vec()));
                    alone.into_iter().next().map(|(_, p)| p)
                });
            }
        }
    }
    std::process::exit(i32::from(found > 0));
}
