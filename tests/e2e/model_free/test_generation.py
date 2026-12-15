from satyrn_agent._generated.config import ConfigDocument
from satyrn_agent.config import DFlashMode, MTPMode, ReasoningEffort
from satyrn_agent.config_io import config_from_dict


def test_generated_config_document_feeds_the_parser() -> None:
    document = ConfigDocument(dflash="off")

    assert config_from_dict(document).dflash is DFlashMode.OFF


def test_generated_config_document_carries_builtin_mtp_and_effort_fields() -> None:
    document = ConfigDocument(
        mtp="on",
        builtin_mtp_draft_tokens=2,
        mtp_p_min=0.0,
        reasoning_effort="medium",
    )

    config = config_from_dict(document)

    assert config.mtp is MTPMode.ON
    assert config.builtin_mtp_draft_tokens == 2
    assert config.mtp_p_min == 0.0
    assert config.reasoning_effort is ReasoningEffort.MEDIUM
