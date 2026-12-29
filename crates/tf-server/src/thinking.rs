//! Thinking reserve and tool-call think-budget adjustments on an engine request.
//! Mirrors `thinking_reserve.zig` and `tool_think.zig`.

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Request {
    pub max_tokens: i64,
    pub answer_max: i64,
    pub think_budget: i64,
    pub think_end: Option<u32>,
    pub think_close: Vec<u32>,
}

/// The thinking reserve extends the total reply limit while keeping the original answer quota.
pub fn apply_reserve(request: &mut Request, reserve: i64, room: i64, think_end: Option<u32>) {
    if reserve <= 0 || think_end.is_none() {
        return;
    }
    request.answer_max = request.max_tokens;
    request.max_tokens = request
        .max_tokens
        .saturating_add(reserve)
        .min(room)
        .min(u32::MAX as i64);
    request.think_end = think_end;
}

/// A required or named call closes the think block early enough to leave room for the call.
pub fn apply_tool_think(
    request: &mut Request,
    required: bool,
    think_close: &[u32],
    think_end: Option<u32>,
) {
    if !required || think_close.is_empty() {
        return;
    }
    let room = (request.max_tokens / 4).max(256);
    let cap = request.max_tokens.saturating_sub(room);
    request.think_budget = (if request.think_budget > 0 {
        request.think_budget.min(cap)
    } else {
        cap
    })
    .max(1);
    request.think_close = think_close.to_vec();
    request.think_end = think_end;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reserve_extends_total_but_keeps_answer_quota() {
        let mut r = Request {
            max_tokens: 1000,
            answer_max: 0,
            ..Request::default()
        };
        apply_reserve(&mut r, 0, 8000, Some(7));
        assert_eq!(r, Request {
            max_tokens: 1000,
            answer_max: 0,
            think_budget: 0,
            think_end: None,
            think_close: vec![],
        });
        apply_reserve(&mut r, 500, 8000, None);
        assert_eq!(r.max_tokens, 1000);
        apply_reserve(&mut r, 500, 8000, Some(7));
        assert_eq!(r.answer_max, 1000);
        assert_eq!(r.max_tokens, 1500);
        assert_eq!(r.think_end, Some(7));

        let mut r2 = Request {
            max_tokens: 1000,
            ..Request::default()
        };
        apply_reserve(&mut r2, 9000, 8000, Some(3));
        assert_eq!(r2.max_tokens, 8000);
        assert_eq!(r2.answer_max, 1000);

        let mut r3 = Request {
            max_tokens: u32::MAX as i64,
            ..Request::default()
        };
        apply_reserve(&mut r3, 100, i64::MAX, Some(1));
        assert_eq!(r3.max_tokens, u32::MAX as i64);
    }

    #[test]
    fn tool_think_caps_budget_to_leave_room_and_sets_close() {
        let mut r = Request {
            max_tokens: 4096,
            think_budget: 5000,
            ..Request::default()
        };
        apply_tool_think(&mut r, false, &[1], Some(9));
        assert_eq!(r.think_budget, 5000);
        assert!(r.think_close.is_empty());
        apply_tool_think(&mut r, true, &[], Some(9));
        assert_eq!(r.think_budget, 5000);

        apply_tool_think(&mut r, true, &[1, 2], Some(9));
        assert_eq!(r.think_budget, 3072);
        assert_eq!(r.think_close, vec![1, 2]);
        assert_eq!(r.think_end, Some(9));

        let mut r2 = Request {
            max_tokens: 4096,
            think_budget: 1000,
            ..Request::default()
        };
        apply_tool_think(&mut r2, true, &[3], None);
        assert_eq!(r2.think_budget, 1000);

        let mut r3 = Request {
            max_tokens: 100,
            ..Request::default()
        };
        apply_tool_think(&mut r3, true, &[3], None);
        assert_eq!(r3.think_budget, 1);
    }
}
