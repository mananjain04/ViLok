#![forbid(unsafe_code)]

#[path = "../src/constant_fold_prototype.rs"]
mod constant_fold_prototype;

use std::collections::BTreeMap;

use constant_fold_prototype::{BinOp, ConstVal, Expr, FoldError, eval_expr, fold_expr};

fn assert_equivalent(expr: &Expr, locals: &BTreeMap<String, ConstVal>, limit: u64) {
    let folded = fold_expr(expr);
    let orig = eval_expr(expr, locals, limit);
    let opt = eval_expr(&folded, locals, limit);
    assert_eq!(orig, opt, "mismatch for expr={expr:?}, folded={folded:?}");
}

#[test]
fn folds_pure_arithmetic_and_preserves_step_budget() {
    let expr = Expr::binary(
        BinOp::Add,
        Expr::binary(BinOp::Mul, Expr::int(6), Expr::int(7)),
        Expr::int(3),
    );
    let folded = fold_expr(&expr);
    assert_eq!(
        folded,
        Expr::Const {
            value: ConstVal::Int(45),
            steps: 5,
        }
    );
    let locals = BTreeMap::new();
    assert_equivalent(&expr, &locals, 100);
    // Exact boundary: 5 steps succeed, 4 steps fail identically.
    assert_equivalent(&expr, &locals, 5);
    assert_equivalent(&expr, &locals, 4);
}

#[test]
fn mixed_constant_and_dynamic_expression_is_equivalent() {
    let expr = Expr::binary(
        BinOp::Add,
        Expr::binary(BinOp::Mul, Expr::int(2), Expr::int(5)),
        Expr::local("x"),
    );
    let mut locals = BTreeMap::new();
    locals.insert("x".to_string(), ConstVal::Int(11));

    let folded = fold_expr(&expr);
    assert!(matches!(folded, Expr::Binary { .. }));
    assert_equivalent(&expr, &locals, 100);
    assert_eq!(eval_expr(&folded, &locals, 100).0, Ok(ConstVal::Int(21)));
}

#[test]
fn overflow_and_division_by_zero_inside_try_remain_unfolded() {
    let locals = BTreeMap::new();
    let div_zero = Expr::try_expr(
        Expr::binary(BinOp::Div, Expr::int(10), Expr::int(0)),
        Expr::int(99),
    );
    let folded_div = fold_expr(&div_zero);
    assert_eq!(folded_div, div_zero);
    assert_eq!(
        eval_expr(&folded_div, &locals, 100).0,
        Ok(ConstVal::Int(99))
    );
    assert_equivalent(&div_zero, &locals, 100);

    let overflow = Expr::binary(BinOp::Add, Expr::int(i128::MAX), Expr::int(1));
    let folded_ov = fold_expr(&overflow);
    assert_eq!(folded_ov, overflow);
    assert_eq!(
        eval_expr(&folded_ov, &locals, 100).0,
        Err(FoldError::Overflow)
    );
    assert_equivalent(&overflow, &locals, 100);
}

#[test]
fn short_circuit_order_and_step_cost_are_preserved() {
    let locals = BTreeMap::new();
    // false AND (1 / 0) must not evaluate RHS and must return false in 2 steps.
    let short_and = Expr::binary(
        BinOp::And,
        Expr::boolean(false),
        Expr::binary(BinOp::Div, Expr::int(1), Expr::int(0)),
    );
    assert_equivalent(&short_and, &locals, 100);
    assert_eq!(
        eval_expr(&fold_expr(&short_and), &locals, 100),
        (Ok(ConstVal::Bool(false)), 2)
    );

    // true OR (1 / 0) must not evaluate RHS.
    let short_or = Expr::binary(
        BinOp::Or,
        Expr::boolean(true),
        Expr::binary(BinOp::Div, Expr::int(1), Expr::int(0)),
    );
    assert_equivalent(&short_or, &locals, 100);
    assert_eq!(
        eval_expr(&fold_expr(&short_or), &locals, 100),
        (Ok(ConstVal::Bool(true)), 2)
    );
}

#[test]
fn sub_lt_eq_and_underflow_are_handled_exactly() {
    let locals = BTreeMap::new();
    let cmp = Expr::binary(
        BinOp::Eq,
        Expr::binary(
            BinOp::Lt,
            Expr::binary(BinOp::Sub, Expr::int(10), Expr::int(4)),
            Expr::int(7),
        ),
        Expr::boolean(true),
    );
    assert_equivalent(&cmp, &locals, 100);
    assert_eq!(
        eval_expr(&fold_expr(&cmp), &locals, 100).0,
        Ok(ConstVal::Bool(true))
    );

    let underflow = Expr::binary(BinOp::Sub, Expr::int(i128::MIN), Expr::int(1));
    assert_eq!(fold_expr(&underflow), underflow);
    assert_eq!(
        eval_expr(&underflow, &locals, 100).0,
        Err(FoldError::Overflow)
    );
}
