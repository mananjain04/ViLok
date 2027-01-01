//! Isolated, safe-Rust deterministic checked-program constant-folding prototype (#425).
//! Zero external dependencies, zero unsafe, no I/O, no changes to the live interpreter.
//!
//! Conservatively folds pure arithmetic and boolean expressions using checked exact
//! `i128` / `bool` semantics while preserving evaluation order, catchable errors in
//! `Try` blocks, short-circuit behavior, and observable execution step budgets.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstVal {
    Int(i128),
    Bool(bool),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FoldError {
    DivisionByZero,
    Overflow,
    TypeMismatch,
    UnknownLocal,
    StepLimitExceeded,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Lt,
    Eq,
    And,
    Or,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Expr {
    Const {
        value: ConstVal,
        /// Preserved logical step cost so folding never alters observable budget.
        steps: u64,
    },
    Local(String),
    Binary {
        op: BinOp,
        left: Box<Expr>,
        right: Box<Expr>,
    },
    /// Catchable error boundary: any division-by-zero inside is handled by `fallback`.
    Try {
        body: Box<Expr>,
        fallback: Box<Expr>,
    },
}

impl Expr {
    pub fn int(n: i128) -> Self {
        Self::Const {
            value: ConstVal::Int(n),
            steps: 1,
        }
    }

    pub fn boolean(b: bool) -> Self {
        Self::Const {
            value: ConstVal::Bool(b),
            steps: 1,
        }
    }

    pub fn local(name: &str) -> Self {
        Self::Local(name.to_string())
    }

    pub fn binary(op: BinOp, left: Expr, right: Expr) -> Self {
        Self::Binary {
            op,
            left: Box::new(left),
            right: Box::new(right),
        }
    }

    pub fn try_expr(body: Expr, fallback: Expr) -> Self {
        Self::Try {
            body: Box::new(body),
            fallback: Box::new(fallback),
        }
    }
}

/// Conservatively fold constant subexpressions without changing observable semantics or budget.
pub fn fold_expr(expr: &Expr) -> Expr {
    match expr {
        Expr::Const { .. } | Expr::Local(_) => expr.clone(),
        Expr::Try { body, fallback } => Expr::Try {
            body: Box::new(fold_expr(body)),
            fallback: Box::new(fold_expr(fallback)),
        },
        Expr::Binary { op, left, right } => {
            let l = fold_expr(left);
            let r = fold_expr(right);
            match (&l, &r) {
                (
                    Expr::Const {
                        value: lv,
                        steps: ls,
                    },
                    Expr::Const {
                        value: rv,
                        steps: rs,
                    },
                ) => {
                    // For short-circuit operators, only fold when both sides are already pure
                    // constants, keeping the exact runtime step cost.
                    let step_cost = match (*op, *lv) {
                        (BinOp::And, ConstVal::Bool(false)) | (BinOp::Or, ConstVal::Bool(true)) => {
                            ls.saturating_add(1)
                        }
                        _ => ls.saturating_add(*rs).saturating_add(1),
                    };
                    if let Ok(folded) = eval_bin_op(*op, *lv, *rv) {
                        Expr::Const {
                            value: folded,
                            steps: step_cost,
                        }
                    } else {
                        // Overflow, division by zero, or type mismatch: leave unfolded so
                        // runtime error semantics and catchable Try behavior stay exact.
                        Expr::Binary {
                            op: *op,
                            left: Box::new(l),
                            right: Box::new(r),
                        }
                    }
                }
                _ => Expr::Binary {
                    op: *op,
                    left: Box::new(l),
                    right: Box::new(r),
                },
            }
        }
    }
}

/// Evaluate an expression with a strict logical step budget.
pub fn eval_expr(
    expr: &Expr,
    locals: &BTreeMap<String, ConstVal>,
    step_limit: u64,
) -> (Result<ConstVal, FoldError>, u64) {
    let mut used = 0u64;
    let res = eval_inner(expr, locals, step_limit, &mut used);
    (res, used)
}

fn spend(used: &mut u64, limit: u64, amount: u64) -> Result<(), FoldError> {
    match used.checked_add(amount) {
        Some(next) if next <= limit => {
            *used = next;
            Ok(())
        }
        _ => {
            *used = limit;
            Err(FoldError::StepLimitExceeded)
        }
    }
}

fn eval_inner(
    expr: &Expr,
    locals: &BTreeMap<String, ConstVal>,
    limit: u64,
    used: &mut u64,
) -> Result<ConstVal, FoldError> {
    match expr {
        Expr::Const { value, steps } => {
            spend(used, limit, *steps)?;
            Ok(*value)
        }
        Expr::Local(name) => {
            spend(used, limit, 1)?;
            locals.get(name).copied().ok_or(FoldError::UnknownLocal)
        }
        Expr::Binary { op, left, right } => {
            let lv = eval_inner(left, locals, limit, used)?;
            // Short-circuit evaluation order preserved before evaluating RHS.
            match (*op, lv) {
                (BinOp::And, ConstVal::Bool(false)) => {
                    spend(used, limit, 1)?;
                    return Ok(ConstVal::Bool(false));
                }
                (BinOp::Or, ConstVal::Bool(true)) => {
                    spend(used, limit, 1)?;
                    return Ok(ConstVal::Bool(true));
                }
                _ => {}
            }
            let rv = eval_inner(right, locals, limit, used)?;
            spend(used, limit, 1)?;
            eval_bin_op(*op, lv, rv)
        }
        Expr::Try { body, fallback } => match eval_inner(body, locals, limit, used) {
            Ok(v) => Ok(v),
            // Step limit exhaustion is uncatchable.
            Err(FoldError::StepLimitExceeded) => Err(FoldError::StepLimitExceeded),
            Err(_) => eval_inner(fallback, locals, limit, used),
        },
    }
}

fn eval_bin_op(op: BinOp, left: ConstVal, right: ConstVal) -> Result<ConstVal, FoldError> {
    match (op, left, right) {
        (BinOp::Add, ConstVal::Int(a), ConstVal::Int(b)) => a
            .checked_add(b)
            .map(ConstVal::Int)
            .ok_or(FoldError::Overflow),
        (BinOp::Sub, ConstVal::Int(a), ConstVal::Int(b)) => a
            .checked_sub(b)
            .map(ConstVal::Int)
            .ok_or(FoldError::Overflow),
        (BinOp::Mul, ConstVal::Int(a), ConstVal::Int(b)) => a
            .checked_mul(b)
            .map(ConstVal::Int)
            .ok_or(FoldError::Overflow),
        (BinOp::Div, ConstVal::Int(a), ConstVal::Int(b)) => {
            if b == 0 {
                Err(FoldError::DivisionByZero)
            } else {
                a.checked_div(b)
                    .map(ConstVal::Int)
                    .ok_or(FoldError::Overflow)
            }
        }
        (BinOp::Lt, ConstVal::Int(a), ConstVal::Int(b)) => Ok(ConstVal::Bool(a < b)),
        (BinOp::Eq, a, b) => Ok(ConstVal::Bool(a == b)),
        (BinOp::And, ConstVal::Bool(a), ConstVal::Bool(b)) => Ok(ConstVal::Bool(a && b)),
        (BinOp::Or, ConstVal::Bool(a), ConstVal::Bool(b)) => Ok(ConstVal::Bool(a || b)),
        _ => Err(FoldError::TypeMismatch),
    }
}
