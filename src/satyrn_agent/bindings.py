"""Optional native declarations discovered through ds4-py's ABI manifest."""

from ds4py._native.bindings import Binding

DFLASH_BINDINGS: tuple[Binding, ...] = (
    Binding("ds4_engine_has_dflash", "bool ds4_engine_has_dflash(ds4_engine *e)", required=False),
    Binding("ds4_engine_verify_rows", "int ds4_engine_verify_rows(ds4_engine *e)", required=False),
    Binding(
        "ds4_session_set_verify_mode",
        "int ds4_session_set_verify_mode(ds4_session *s, int mode)",
        required=False,
    ),
    Binding(
        "ds4_session_dflash_draft",
        "int ds4_session_dflash_draft(ds4_session *s, int anchor, int n_max, int *draft, char *err, size_t errlen)",
        required=False,
    ),
    Binding(
        "ds4_session_verify",
        "int ds4_session_verify(ds4_session *s, int anchor, const int *draft, int n_draft, char *err, size_t errlen)",
        required=False,
    ),
    Binding(
        "ds4_session_verify_select",
        "int ds4_session_verify_select(ds4_session *s, int row)",
        required=False,
    ),
    Binding(
        "ds4_session_verify_commit",
        "int ds4_session_verify_commit(ds4_session *s, int n_rows, char *err, size_t errlen)",
        required=False,
    ),
)

COMMON_BINDINGS: tuple[Binding, ...] = (
    Binding(
        "ds4_engine_sampling_defaults",
        "void ds4_engine_sampling_defaults(ds4_engine *e, float *temperature, int *top_k, float *top_p, float *min_p)",
        required=False,
    ),
    # Task 2 capability identity. ``ds4_variant`` is an int-valued enum; the
    # ds4-py declaration vocabulary has no enum type, so the ABI is declared as
    # its exact integer representation.
    Binding(
        "ds4_engine_model_variant",
        "int ds4_engine_model_variant(const ds4_engine *e)",
        required=False,
    ),
    Binding(
        "ds4_engine_has_reasoning_effort",
        "bool ds4_engine_has_reasoning_effort(ds4_engine *e)",
        required=False,
    ),
    Binding(
        "ds4_engine_device_compute_capability",
        "int ds4_engine_device_compute_capability(ds4_engine *e)",
        required=False,
    ),
    # Bonsai 2.5 Metal prefill numerics: -1 environment default, 0 compensated,
    # 1 rounded. Returns the effective mode, or -1 when the engine refuses.
    Binding(
        "ds4_engine_set_bonsai25_mpp_rounded",
        "int ds4_engine_set_bonsai25_mpp_rounded(ds4_engine *e, int mode)",
        required=False,
    ),
)

MTP_BINDINGS: tuple[Binding, ...] = (
    # Task 7 built-in MTP ABI. These stay separate from the DFlash bindings so
    # an older Qwen library still resolves DFlash normally.
    Binding(
        "ds4_engine_has_builtin_mtp",
        "bool ds4_engine_has_builtin_mtp(ds4_engine *e)",
        required=False,
    ),
    Binding(
        "ds4_engine_builtin_mtp_verify_rows",
        "int ds4_engine_builtin_mtp_verify_rows(ds4_engine *e)",
        required=False,
    ),
    Binding(
        "ds4_session_builtin_mtp_configure",
        "int ds4_session_builtin_mtp_configure(ds4_session *s, int mode, int draft_tokens, float p_min, char *err, size_t errlen)",
        required=False,
    ),
    Binding(
        "ds4_session_builtin_mtp_draft",
        "int ds4_session_builtin_mtp_draft(ds4_session *s, int anchor, int n_max, int *draft, char *err, size_t errlen)",
        required=False,
    ),
    Binding(
        "ds4_session_builtin_mtp_verify",
        "int ds4_session_builtin_mtp_verify(ds4_session *s, int anchor, const int *draft, int n_draft, char *err, size_t errlen)",
        required=False,
    ),
    Binding(
        "ds4_session_builtin_mtp_verify_select",
        "int ds4_session_builtin_mtp_verify_select(ds4_session *s, int row)",
        required=False,
    ),
    Binding(
        "ds4_session_builtin_mtp_verify_commit",
        "int ds4_session_builtin_mtp_verify_commit(ds4_session *s, int n_rows, char *err, size_t errlen)",
        required=False,
    ),
    Binding(
        "ds4_session_builtin_mtp_metrics",
        "int ds4_session_builtin_mtp_metrics(ds4_session *s, uint64_t *committed_blocks, uint64_t *drafts_offered, uint64_t *drafts_accepted, uint64_t *discarded_tails)",
        required=False,
    ),
)

BINDINGS = (*DFLASH_BINDINGS, *COMMON_BINDINGS, *MTP_BINDINGS)
