from enum import StrEnum


class CellStatus(StrEnum):
    COMPLETE = "complete"
    FAILED = "failed"
    BLOCKED_EXTERNAL = "blocked_external"
    UNSUPPORTED_STRUCTURAL = "unsupported_structural"
    NOT_EVALUABLE = "not_evaluable"
    ABSTAIN_KEEP_NO_ACTION = "abstain_keep_no_action"
