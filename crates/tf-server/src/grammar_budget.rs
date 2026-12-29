//! Request-time budget refusals retain resource, deadline and slot causes.
//! Mirrors `grammar_budget.zig`.

use crate::errors::{Cx, Kind};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Readiness {
    Ready,
    OverWork,
    OverEdges,
    OverBytes,
    Timeout,
    Slots,
    Uncovered,
}

/// The refusal message for a readiness, or None when ready.
pub fn message(ready: Readiness) -> Option<&'static str> {
    match ready {
        Readiness::Ready => None,
        Readiness::OverWork => {
            Some("grammar_budget exploration exceeded its work limit; send the request without grammar_budget")
        }
        Readiness::OverEdges => {
            Some("grammar_budget exploration exceeded its successor-edge limit; send the request without grammar_budget")
        }
        Readiness::OverBytes => {
            Some("grammar_budget exploration exceeded its table-memory limit; send the request without grammar_budget")
        }
        Readiness::Timeout => {
            Some("grammar_budget exploration exceeded its time limit; retry or send the request without grammar_budget")
        }
        Readiness::Slots => {
            Some("grammar_budget timed out waiting for a compile slot; retry or send the request without grammar_budget")
        }
        Readiness::Uncovered => {
            Some("grammar_budget cannot be kept for this grammar: it uses token-level, budgeted, captured or left-recursive rules")
        }
    }
}

/// The three outcomes of probing the grammar budget API before checking readiness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BudgetState {
    MissingLibrary,
    ExplorationFailed,
    Ready(Readiness),
}

/// `require`: missing API, failed exploration or a non-ready result is refused with its own cause.
pub fn require(state: BudgetState) -> Result<(), Cx> {
    match state {
        BudgetState::MissingLibrary => Err(Cx::new(
            Kind::Request,
            "grammar_budget needs a current libtfgrammar: rebuild with zig build grammar or use a release archive's lib/",
        )),
        BudgetState::ExplorationFailed => Err(Cx::new(
            Kind::Request,
            "grammar_budget exploration failed; retry or send the request without grammar_budget",
        )),
        BudgetState::Ready(ready) => match message(ready) {
            Some(why) => Err(Cx::new(Kind::Request, why)),
            None => Ok(()),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readiness_messages_and_require() {
        assert!(require(BudgetState::Ready(Readiness::Ready)).is_ok());
        assert_eq!(
            require(BudgetState::MissingLibrary).unwrap_err().message,
            "grammar_budget needs a current libtfgrammar: rebuild with zig build grammar or use a release archive's lib/"
        );
        assert_eq!(
            require(BudgetState::ExplorationFailed).unwrap_err().message,
            "grammar_budget exploration failed; retry or send the request without grammar_budget"
        );
        assert_eq!(
            require(BudgetState::Ready(Readiness::OverWork)).unwrap_err().message,
            "grammar_budget exploration exceeded its work limit; send the request without grammar_budget"
        );
        assert_eq!(
            message(Readiness::OverEdges),
            Some("grammar_budget exploration exceeded its successor-edge limit; send the request without grammar_budget")
        );
        assert_eq!(
            message(Readiness::OverBytes),
            Some("grammar_budget exploration exceeded its table-memory limit; send the request without grammar_budget")
        );
        assert_eq!(
            message(Readiness::Timeout),
            Some("grammar_budget exploration exceeded its time limit; retry or send the request without grammar_budget")
        );
        assert_eq!(
            message(Readiness::Slots),
            Some("grammar_budget timed out waiting for a compile slot; retry or send the request without grammar_budget")
        );
        assert_eq!(
            message(Readiness::Uncovered),
            Some("grammar_budget cannot be kept for this grammar: it uses token-level, budgeted, captured or left-recursive rules")
        );
    }
}
