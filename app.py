from __future__ import annotations

from pathlib import Path
from datetime import timedelta
import io, zipfile, traceback, copy
import pandas as pd
import numpy as np
import streamlit as st

import daily_ladder_engine as eng
from daily_ladder_engine import (
    read_history, apply_exclusions, derive_seed_events, read_seed_list, apply_seed_override,
    load_profiles, build_full_enumeration, build_stream_gate, build_q2_contenders, build_step2_candidate_base, apply_step2_transition,
    add_rowcount_buckets, _standardize_step2_for_v5, norm4,
    QUALIFICATION_METHODS, CORE_METHODS, STREAM_METHODS,
)

BUILD_ID = "DL_V17_BUCKET_BASIS_FIX"
BUILD_LABEL = "DL V17 — Step 2 bucket basis fix"
APP_DIR = Path(__file__).resolve().parent
OUT_ROOT = APP_DIR / "outputs"
UPLOAD_DIR = APP_DIR / "runtime_uploads"
PROFILE_DIR = APP_DIR / "profiles"
OUT_ROOT.mkdir(exist_ok=True)
UPLOAD_DIR.mkdir(exist_ok=True)

st.set_page_config(page_title="P4 Daily Ladder V17", layout="wide")

DEFAULTS = {
    "hist0": None, "hist": None, "events": None, "exclusion_audit": None, "meta": {},
    "full": None, "gate": None, "q2": None, "step2_base": None, "step2": None, "step2_core_counts": None, "step2_stream_counts": None,
    "q": None, "step3_candidate": None, "core_counts": None, "stream_counts": None, "step3_locked": None,
    "main": None, "border": None, "combined": None, "full_ranked": None, "saved_dir": None,
    "status": {str(i): "Not run" for i in range(6)}, "errors": {},
}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, copy.deepcopy(v))

# Critical Streamlit Cloud fix: after a new deployment, old in-browser session_state can
# survive and leave Step 3 looking at stale/empty Step 2 objects from a previous build.
# V17 clears pipeline state whenever the build id changes, forcing a clean Step 0→2 rerun.
if st.session_state.get("_active_build_id") != BUILD_ID:
    for k, v in DEFAULTS.items():
        st.session_state[k] = copy.deepcopy(v)
    st.session_state["_active_build_id"] = BUILD_ID


def set_status(step, msg, err=None):
    st.session_state.status[str(step)] = msg
    if err:
        st.session_state.errors[str(step)] = err
    else:
        st.session_state.errors.pop(str(step), None)


def reset_after(step):
    keys = {
        0: ["full","gate","q2","step2_base","step2","step2_core_counts","step2_stream_counts","q","step3_candidate","core_counts","stream_counts","step3_locked","main","border","combined","full_ranked","saved_dir"],
        1: ["gate","q2","step2_base","step2","step2_core_counts","step2_stream_counts","q","step3_candidate","core_counts","stream_counts","step3_locked","main","border","combined","full_ranked","saved_dir"],
        2: ["q","step3_candidate","core_counts","stream_counts","step3_locked","main","border","combined","full_ranked","saved_dir"],
        3: ["main","border","combined","full_ranked","saved_dir"],
        4: ["saved_dir"],
    }
    for k in keys.get(step, []):
        st.session_state[k] = DEFAULTS[k]
    for i in range(step+1, 6):
        set_status(i, "Not run")


def save_uploaded(uploaded, filename):
    if uploaded is None:
        return None
    path = UPLOAD_DIR / filename
    path.write_bytes(uploaded.getvalue())
    return path


def failbox(step):
    err = st.session_state.errors.get(str(step))
    if err:
        st.error(f"Step {step} failed. The technical detail below shows where it failed.")
        with st.expander(f"Step {step} failure details", expanded=True):
            st.code(err[:12000])


def nrows(name):
    df = st.session_state.get(name)
    return 0 if df is None else len(df)


def first_cols(df, cols):
    if df is None or df.empty:
        return pd.DataFrame()
    keep = [c for c in cols if c in df.columns]
    return df[keep + [c for c in df.columns if c not in keep]].copy()


def display_rows(df):
    cols = ["candidate_rank","step2_x15_rank","stream_gate_rank","stream","seed","core","member","final_plus_transition_x15","profile_final_member_score","transition_compat_score","major_support_count","good_transition_count","bad_transition_count","v5_standard_major_support_count","v5_standard_good_transition_count","v5_standard_bad_transition_count","core_row_count","core_row_count_rank","core_is_max","core_is_min","core_above_mean","core_at_or_above_mean","core_above_median","core_at_or_above_median","core_at_or_below_median","stream_row_count","stream_row_count_rank","stream_is_max","stream_is_min","stream_above_mean","stream_at_or_above_mean","stream_above_median","stream_at_or_above_median","stream_at_or_below_median","transition_detail"]
    return first_cols(df, cols)


def display_playlist(df):
    cols = ["playlist_rank","playlist_section","full_playlist_rank","play_date","history_through","seed_list_date","stream_gate_section","stream_gate_rank","state_abbrev","game_name","stream","seed","core","member","final_plus_transition_x15","profile_final_member_score","transition_compat_score","core_row_count","core_row_count_rank","stream_row_count","stream_row_count_rank","reason_code"]
    return first_cols(df, cols)


def standard_qualified(step2, qualification):
    df = _standardize_step2_for_v5(step2)
    masks = {
        "all_rows": pd.Series(True, index=df.index),
        "safe_no_bad": df["v5_standard_bad_transition_count"].le(0),
        "aggressive_good1_no_bad": df["v5_standard_good_transition_count"].ge(1) & df["v5_standard_bad_transition_count"].le(0),
        "major_ge4": df["v5_standard_major_support_count"].ge(4),
        "major_ge4_and_aggressive": df["v5_standard_major_support_count"].ge(4) & df["v5_standard_good_transition_count"].ge(1) & df["v5_standard_bad_transition_count"].le(0),
    }
    if qualification not in masks:
        raise ValueError(f"Unknown qualification standard: {qualification}")
    return df[masks[qualification]].copy()

def step2_handoff_diagnostics(step2):
    """Return standardized Step 2 rows plus a compact handoff/qualification report.

    Step 3 must never guess. It should say exactly how many Step 2 rows are
    available and how many would enter each qualification choice before manual
    keep/delete.
    """
    if step2 is None:
        raise ValueError("Step 2 has not been run. Run Step 2 before Step 3.")
    raw_rows = len(step2)
    if raw_rows == 0:
        raise ValueError("Step 2 exists but has 0 rows. Rerun Step 2; Step 3 cannot be populated from an empty Step 2 table.")
    df = _standardize_step2_for_v5(step2)
    required = ["play_date", "stream", "seed", "core", "member", "final_plus_transition_x15",
                "profile_final_member_score", "v5_standard_major_support_count",
                "v5_standard_good_transition_count", "v5_standard_bad_transition_count", "stream_gate_rank"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Step 2 is present but missing columns needed for Step 3: {missing}. Rerun Step 2 with this build.")
    masks = {
        "major_ge4_and_aggressive": df["v5_standard_major_support_count"].ge(4) & df["v5_standard_good_transition_count"].ge(1) & df["v5_standard_bad_transition_count"].le(0),
        "major_ge4": df["v5_standard_major_support_count"].ge(4),
        "aggressive_good1_no_bad": df["v5_standard_good_transition_count"].ge(1) & df["v5_standard_bad_transition_count"].le(0),
        "safe_no_bad": df["v5_standard_bad_transition_count"].le(0),
        "all_rows": pd.Series(True, index=df.index),
    }
    rows=[]
    for name in QUALIFICATION_METHODS:
        m = masks[name]
        sub = df[m].copy()
        rows.append({
            "qualification_standard": name,
            "rows_entering_step3_before_core_stream_methods": int(m.sum()),
            "cores": int(sub["core"].nunique()) if not sub.empty else 0,
            "streams": int(sub["stream"].nunique()) if not sub.empty else 0,
            "members": int(sub["member"].nunique()) if not sub.empty else 0,
        })
    report = pd.DataFrame(rows)
    return df, report

def step2_handoff_summary(step2):
    if step2 is None or len(step2) == 0:
        return pd.DataFrame([{
            "step2_rows_available": 0,
            "status": "NOT READY — run Step 2 first",
            "required_next_action": "Run Step 2, then Step 3"
        }])
    df, rep = step2_handoff_diagnostics(step2)
    default_rows = int(rep.loc[rep["qualification_standard"].eq("major_ge4_and_aggressive"), "rows_entering_step3_before_core_stream_methods"].iloc[0])
    return pd.DataFrame([{
        "step2_rows_available": len(df),
        "columns_available": len(df.columns),
        "default_major_ge4_and_aggressive_rows": default_rows,
        "streams": int(df["stream"].nunique()),
        "cores": int(df["core"].nunique()),
        "members": int(df["member"].nunique()),
        "status": "READY FOR STEP 3" if default_rows > 0 else "READY, BUT SELECTED DEFAULT WOULD PRODUCE 0 ROWS",
        "required_next_action": "Run Step 3; use the qualification preview below to choose your standard"
    }])


def apply_methods(q, core_method, stream_method):
    q2, cc, sc = add_rowcount_buckets(q)
    if q2.empty:
        # Do not KeyError on bucket flags when a selected qualification produces zero rows.
        # The UI will show the zero-row candidate table and let the user change settings.
        q2["candidate_rank"] = pd.Series(dtype="int")
        return q2, cc, sc
    # Defensive fill for older/broken intermediate files that may lack bucket flags.
    for col in ["core_is_max","core_is_min","core_above_median","core_at_or_above_median",
                "stream_above_median","stream_at_or_above_median","stream_at_or_below_median"]:
        if col not in q2.columns:
            q2[col] = False
    for col in ["core_row_count_rank","stream_row_count_rank"]:
        if col not in q2.columns:
            q2[col] = 999999
    core_masks = {
        "CORE_all": pd.Series(True, index=q2.index),
        "CORE_max": q2["core_is_max"],
        "CORE_top2": q2["core_row_count_rank"].le(2),
        "CORE_top3": q2["core_row_count_rank"].le(3),
        "CORE_above_median": q2["core_above_median"],
        "CORE_at_or_above_median": q2["core_at_or_above_median"],
        "CORE_minmax_rescue": q2["core_is_max"] | q2["core_is_min"],
        "CORE_top2_minmax_rescue": q2["core_row_count_rank"].le(2) | q2["core_is_min"] | q2["core_is_max"],
    }
    stream_masks = {
        "STREAM_all": pd.Series(True, index=q2.index),
        "STREAM_above_median": q2["stream_above_median"],
        "STREAM_at_or_above_median": q2["stream_at_or_above_median"],
        "STREAM_at_or_below_median": q2["stream_at_or_below_median"],
        "STREAM_remove_highest5_crowded": ~q2["stream_row_count_rank"].le(5),
        "STREAM_remove_highest10_crowded": ~q2["stream_row_count_rank"].le(10),
    }
    if core_method not in core_masks:
        raise ValueError(f"Unknown core method: {core_method}")
    if stream_method not in stream_masks:
        raise ValueError(f"Unknown stream method: {stream_method}")
    cand = q2[core_masks[core_method] & stream_masks[stream_method]].copy()
    sort_cols = [c for c in ["final_plus_transition_x15","profile_final_member_score","v5_standard_major_support_count","all_support_count","stream_gate_rank","stream","core","member"] if c in cand.columns]
    asc = [False, False, False, False, True, True, True, True][:len(sort_cols)]
    if sort_cols:
        cand = cand.sort_values(sort_cols, ascending=asc).reset_index(drop=True)
    cand["candidate_rank"] = range(1, len(cand)+1)
    return cand, cc, sc


def playlist_from_locked(locked, qualification, core_method, stream_method, main_gate, border_ct, include_borderline, main_limit):
    d = locked.copy()
    for c in ["stream_gate_rank","final_plus_transition_x15","profile_final_member_score","v5_standard_major_support_count","all_support_count"]:
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    if "stream_gate_rank" in d.columns:
        main_cand = d[d["stream_gate_rank"].le(int(main_gate))].copy()
        border = d[(d["stream_gate_rank"].gt(int(main_gate))) & (d["stream_gate_rank"].le(int(main_gate)+int(border_ct)))].copy()
    else:
        main_cand = d.copy(); border = d.iloc[0:0].copy()
    sort_cols = [c for c in ["final_plus_transition_x15","profile_final_member_score","v5_standard_major_support_count","all_support_count","stream_gate_rank","stream","core","member"] if c in d.columns]
    asc = [False, False, False, False, True, True, True, True][:len(sort_cols)]
    full = d.sort_values(sort_cols, ascending=asc).reset_index(drop=True) if sort_cols else d.reset_index(drop=True)
    full["full_playlist_rank"] = range(1, len(full)+1)
    key_cols = [c for c in ["play_date","stream","core","member","seed"] if c in full.columns]
    rank_map = full[key_cols + ["full_playlist_rank"]].copy() if key_cols else pd.DataFrame()
    main = main_cand.sort_values(sort_cols, ascending=asc).head(int(main_limit)).reset_index(drop=True) if sort_cols else main_cand.head(int(main_limit)).reset_index(drop=True)
    if key_cols and not rank_map.empty:
        main = main.merge(rank_map, on=key_cols, how="left")
    main["playlist_rank"] = range(1, len(main)+1)
    main["playlist_section"] = f"MAIN_N{int(main_gate)}_RECOMMENDED"
    border = border.sort_values(sort_cols, ascending=asc).reset_index(drop=True) if sort_cols else border.reset_index(drop=True)
    if key_cols and not rank_map.empty and not border.empty:
        border = border.merge(rank_map, on=key_cols, how="left")
    border["playlist_rank"] = range(len(main)+1, len(main)+1+len(border))
    border["playlist_section"] = f"STREAM_BORDERLINE_RANK_{int(main_gate)+1}_{int(main_gate)+int(border_ct)}"
    combined = pd.concat([main, border if include_borderline else border.iloc[0:0]], ignore_index=True)
    for x in [full, main, border, combined]:
        if x.empty: continue
        x["state_abbrev"] = x["stream"].astype(str).str.split("|").str[0].str.strip() if "stream" in x else ""
        x["game_name"] = x["stream"].astype(str).str.split("|").str[1:].str.join("|").str.strip() if "stream" in x else ""
        x["stream_gate_section"] = np.where(pd.to_numeric(x.get("stream_gate_rank", 9999), errors="coerce").le(int(main_gate)), "N47_MAIN", "N47_PLUS3_STREAM_BORDERLINE")
        x["reason_code"] = f"{qualification} + {core_method} + {stream_method} + manual Step 3 keep/delete"
        for col, width in [("seed",4),("core",3),("member",4)]:
            if col in x.columns:
                x[col] = x[col].map(lambda v: norm4(v) if width==4 else str(v).replace(".0","").zfill(3)[-3:])
    return main, border, combined, full


def write_txt(path, final, qualification, core_method, stream_method, main_gate, border_ct):
    lines = [BUILD_ID]
    if final is not None and not final.empty:
        pd0 = str(final.get("play_date", pd.Series([""])).iloc[0])
        ht0 = str(final.get("history_through", pd.Series([""])).iloc[0])
        sd0 = str(final.get("seed_list_date", pd.Series([ht0])).iloc[0]) if "seed_list_date" in final else ht0
    else:
        pd0 = ht0 = sd0 = ""
    lines += [f"PLAYLIST_DATE: {pd0}", f"HISTORY_THROUGH: {ht0}", f"SEED_LIST_DATE: {sd0 or ht0}", f"METHOD: {qualification} / {core_method} / {stream_method}", f"STREAM GATE: N{main_gate}+{border_ct} stream-borderline", ""]
    if final is not None and not final.empty:
        for _, r in final.iterrows():
            rank = int(float(r.get("playlist_rank", 0))) if str(r.get("playlist_rank", "")).strip() else 0
            sg = int(float(r.get("stream_gate_rank", 0))) if str(r.get("stream_gate_rank", "")).strip() else ""
            score = float(r.get("final_plus_transition_x15", 0)) if str(r.get("final_plus_transition_x15", "")).strip() else 0
            lines.append(f"{rank:02d}. [{r.get('playlist_section','')}] {r.get('stream','')} | Seed {norm4(r.get('seed',''))} | Core {str(r.get('core','')).replace('.0','').zfill(3)[-3:]} | MBR {norm4(r.get('member',''))} | Score {score:.3f} | StreamRank {sg}")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def save_outputs():
    meta = st.session_state.meta or {}
    play = str(meta.get("play_date", "unknown")).replace("-", "")
    histthru = str(meta.get("history_through", "unknown")).replace("-", "")
    stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    out = OUT_ROOT / f"{BUILD_ID}_{play}_HIST{histthru}_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    files = {
        "00_STEP0_EXCLUSION_AUDIT.csv": st.session_state.exclusion_audit,
        "01_STEP0_SEEDS_FOR_PLAY_DATE.csv": st.session_state.events,
        "02_STEP1_FULL120_FULL_ENUMERATION.csv": st.session_state.full,
        "03_STREAM_GATE_BASELINE_N47_WITH_WINNER_SCALE_AUDIT.csv": st.session_state.gate,
        "04_Q2_BASE_CONTENDER_ROWS_CORETOP2_MEMTOP1.csv": st.session_state.q2,
        "05_STEP2_CORRECTED_TRANSITION_X15_NO_HARD_DELETE.csv": st.session_state.step2,
        "06_STEP3_ROWS_WITH_CORE_STREAM_BUCKETS.csv": st.session_state.q,
        "07_STEP3_CORE_ROWCOUNT_MEAN_MEDIAN.csv": st.session_state.core_counts,
        "08_STEP3_STREAM_ROWCOUNT_MEAN_MEDIAN.csv": st.session_state.stream_counts,
        "09_STEP3_LOCKED_MANUAL_KEEP_DELETE_ROWS.csv": st.session_state.step3_locked,
        "13_FULL_RANKED_PLAYLIST_SELECTED_METHOD.csv": st.session_state.full_ranked,
        "14_RECOMMENDED_PLAYLIST_MAIN.csv": st.session_state.main,
        "15_STREAM_BORDERLINE_ROWS_N47_PLUS3.csv": st.session_state.border,
        "16_MAIN_PLUS_STREAM_BORDERLINE_PLAYLIST.csv": st.session_state.combined,
    }
    summary = pd.DataFrame([{
        "BUILD": BUILD_ID, "build_label": BUILD_LABEL,
        "play_date": meta.get("play_date",""), "history_through": meta.get("history_through",""),
        "history_rows_loaded": nrows("hist0"), "history_rows_after_step0": nrows("hist"), "seed_streams": nrows("events"),
        "step1_rows": nrows("full"), "stream_gate_rows": nrows("gate"), "q2_rows": nrows("q2"), "step2_rows": nrows("step2"),
        "step3_qualified_rows": nrows("q"), "step3_locked_rows": nrows("step3_locked"), "main_rows": nrows("main"), "borderline_rows": nrows("border"), "combined_rows": nrows("combined"),
        "mirror_filter_used": False, "wide_rescue_pool_used": False, "manual_keep_delete_step": "Step 3"
    }])
    summary.to_csv(out / "00_RUN_SUMMARY.csv", index=False)
    for name, df in files.items():
        (df if df is not None else pd.DataFrame()).to_csv(out / name, index=False)
    write_txt(out / "16_MAIN_PLUS_STREAM_BORDERLINE_PLAYLIST.txt", st.session_state.combined, qualification, core_method, stream_method, main_gate, border_ct)
    zip_path = out.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file(): z.write(p, p.relative_to(out))
    return out, zip_path


def download_file(path, label, key):
    if path and Path(path).exists():
        st.download_button(label, Path(path).read_bytes(), file_name=Path(path).name, key=key)


def step2_bucket_basis(df, basis_name):
    """Rows used only to calculate bucket counts; displayed Step 2 rows are not deleted."""
    if df is None or df.empty:
        return df
    name = str(basis_name or "final_x15_positive")
    x15 = pd.to_numeric(df.get("final_plus_transition_x15"), errors="coerce").fillna(0)
    prof = pd.to_numeric(df.get("profile_final_member_score"), errors="coerce").fillna(0)
    major = pd.to_numeric(df.get("major_support_count"), errors="coerce").fillna(0)
    allsup = pd.to_numeric(df.get("all_support_count"), errors="coerce").fillna(0)
    good = pd.to_numeric(df.get("good_transition_count"), errors="coerce").fillna(0)
    bad = pd.to_numeric(df.get("bad_transition_count"), errors="coerce").fillna(999)
    if name == "all_step2_rows_cartesian_reference":
        mask = pd.Series(True, index=df.index)
    elif name == "final_x15_positive":
        mask = x15.gt(0)
    elif name == "profile_score_positive":
        mask = prof.gt(0)
    elif name == "major_ge2":
        mask = major.ge(2)
    elif name == "major_ge3":
        mask = major.ge(3)
    elif name == "major_ge4":
        mask = major.ge(4)
    elif name == "good_transition_ge1":
        mask = good.ge(1)
    elif name == "good_ge1_no_bad":
        mask = good.ge(1) & bad.le(0)
    elif name == "major_ge3_and_good_ge1":
        mask = major.ge(3) & good.ge(1)
    elif name == "major_ge4_and_good_ge1":
        mask = major.ge(4) & good.ge(1)
    else:
        mask = x15.gt(0)
    return df[mask].copy()


def bucket_combo_preview(df):
    if df is None or df.empty:
        return pd.DataFrame()
    combos = {
        "all_bucketed_rows": pd.Series(True, index=df.index),
        "core_above_mean": df.get("core_above_mean", False),
        "core_at_mean": df.get("core_at_mean", False),
        "core_below_mean": df.get("core_below_mean", False),
        "core_at_or_above_mean": df.get("core_at_or_above_mean", False),
        "core_at_or_below_mean": df.get("core_at_or_below_mean", False),
        "core_above_median": df.get("core_above_median", False),
        "core_at_median": df.get("core_at_median", False),
        "core_below_median": df.get("core_below_median", False),
        "core_at_or_above_median": df.get("core_at_or_above_median", False),
        "core_at_or_below_median": df.get("core_at_or_below_median", False),
        "stream_above_mean": df.get("stream_above_mean", False),
        "stream_at_mean": df.get("stream_at_mean", False),
        "stream_below_mean": df.get("stream_below_mean", False),
        "stream_at_or_above_mean": df.get("stream_at_or_above_mean", False),
        "stream_at_or_below_mean": df.get("stream_at_or_below_mean", False),
        "stream_above_median": df.get("stream_above_median", False),
        "stream_at_median": df.get("stream_at_median", False),
        "stream_below_median": df.get("stream_below_median", False),
        "stream_at_or_above_median": df.get("stream_at_or_above_median", False),
        "stream_at_or_below_median": df.get("stream_at_or_below_median", False),
    }
    rows=[]
    for name, m in combos.items():
        try:
            mask = pd.Series(m, index=df.index).fillna(False).astype(bool)
        except Exception:
            mask = pd.Series(False, index=df.index)
        d = df[mask]
        rows.append({"bucket_combo":name, "rows":len(d), "streams":d["stream"].nunique() if "stream" in d else 0, "cores":d["core"].nunique() if "core" in d else 0, "members":d["member"].nunique() if "member" in d else 0})
    return pd.DataFrame(rows)

# Sidebar
with st.sidebar:
    st.title("DL V17 — Step 2 bucket fix")
    st.caption(BUILD_LABEL)
    st.divider()
    st.subheader("Inputs")
    history_upload = st.file_uploader("Upload full history CSV/TXT", type=["csv","txt","tsv"], key="history_upload")
    seed_upload = st.file_uploader("Optional most recent seed list CSV/TXT", type=["csv","txt","tsv"], key="seed_upload")
    exclude_azmd = st.checkbox("Step 0 exclude AZ/MD", value=True)
    play_date_in = st.text_input("Playlist/play date (blank = history through + 1)", value="")
    history_through_in = st.text_input("History through date (blank = max uploaded history date)", value="")
    st.divider()
    st.subheader("Step 2 settings")
    step2_scope = st.selectbox(
        "Step 2 evidence scope",
        ["watched8_all_members", "watched8_positive_support", "full120_all_members", "legacy_q2_balanced"],
        index=0,
        help="Default is watched8_all_members: N47+3 streams × all watched-8 cores × all 3 members. It does not choke to 100 rows before Step 3. legacy_q2_balanced is comparison only."
    )
    step2_bucket_basis_name = st.selectbox(
        "Step 2 bucket-count basis",
        [
            "final_x15_positive",
            "major_ge3",
            "major_ge4",
            "good_transition_ge1",
            "good_ge1_no_bad",
            "major_ge3_and_good_ge1",
            "major_ge4_and_good_ge1",
            "profile_score_positive",
            "major_ge2",
            "all_step2_rows_cartesian_reference",
        ],
        index=0,
        help="This controls what rows are counted to create above/at/below mean and median buckets. It does NOT delete rows. Do not use the Cartesian reference for decisions; it will often make every core equal."
    )
    st.divider()
    st.subheader("Step 3 settings")
    qualification = st.selectbox("Qualification standard", QUALIFICATION_METHODS, index=QUALIFICATION_METHODS.index("all_rows") if "all_rows" in QUALIFICATION_METHODS else 0)
    core_method = st.selectbox("Core row-count reduction", CORE_METHODS, index=CORE_METHODS.index("CORE_all") if "CORE_all" in CORE_METHODS else 0)
    stream_method = st.selectbox("Stream row-count reduction", STREAM_METHODS, index=STREAM_METHODS.index("STREAM_all") if "STREAM_all" in STREAM_METHODS else 0)
    st.caption("Use all_rows / CORE_all / STREAM_all to do no preset deletion before manual keep/delete.")
    st.divider()
    st.subheader("Step 4 settings")
    main_gate = st.number_input("Main stream gate N", min_value=1, max_value=80, value=47, step=1)
    border_ct = st.number_input("N+ stream-borderline count", min_value=0, max_value=10, value=3, step=1)
    main_limit = st.number_input("Main playlist row cap", min_value=1, max_value=300, value=47, step=1)
    include_borderline = st.checkbox("Include N+ borderlines in combined printable playlist", value=True)
    st.divider()
    st.subheader("Step status")
    for i in range(6):
        s = st.session_state.status.get(str(i), "Not run")
        icon = "✅" if s.startswith("Complete") else "❌" if s.startswith("Failed") else "🟡" if "Ready" in s else "—"
        st.write(f"{icon} Step {i}: {s}")

st.title("P4 Daily Ladder V17 — Step 2 bucket basis fix")
st.caption("Inputs/settings stay in the sidebar. The main screen walks Step 0 through Step 5 with a separate run/apply button for each step.")
st.info("Locked path: Step 0 history/seeds/AZ-MD → Step 1 FULL120 all-core/member enumeration → Step 2 N47+3 stream gate + broad member evidence + corrected seed→member transition x15 + mean/median bucket labels/no hard delete → Step 3 manual keep/delete → Step 4 N47+3 stream-gate split → Step 5 save/download. The old Q2 top2/top1 100-row choke is comparison-only and not the default.")

# top metrics
cols = st.columns(8)
for c, label, val in [
    (cols[0], "Hist rows", nrows("hist0")), (cols[1], "After Step 0", nrows("hist")), (cols[2], "Seeds", nrows("events")),
    (cols[3], "Step 1", nrows("full")), (cols[4], "Step 2 base", nrows("step2_base")), (cols[5], "Step 2", nrows("step2")),
    (cols[6], "Step 3 locked", nrows("step3_locked")), (cols[7], "Final rows", nrows("combined")),
]:
    c.metric(label, f"{val:,}")

with st.expander("What V17 is deliberately preserving from the prior chat", expanded=False):
    st.markdown("""
- Final playlist is **member-level**, not core-only: Stream → Core → Member → Seed → Rank.
- Step 2 is the corrected `profile_final_member_score + 15 × transition_compat_score` overlay plus separate core/stream mean and median bucket labels.
- Step 3 is the manual decision step for core/stream row-count methods and keep/delete.
- N47+3 means stream-gate ranks, not wide rescue rows.
- No mirror hard filter, no wide rescue fishing, no criss-date testing, no early watched-8 Step 1 restriction.
""")

# Step 0
st.header("Step 0 — Load history, verify upload, build seeds")
st.write("Upload full history whenever possible. This step parses the file, normalizes leading zeros, optionally excludes AZ/MD, reports history span/stream counts, and builds the seed rows used by later steps. A separate recent seed list can override same-stream seeds, but a gapped full history is weaker because cadence/profile evidence is stale.")
if st.button("Run Step 0", type="primary", key="run0"):
    try:
        set_status(0, "Running")
        bar = st.progress(0, "Saving upload...")
        if history_upload is None:
            raise ValueError("No full history file uploaded. Step 0 requires history for the exact live profile/rule path.")
        hpath = save_uploaded(history_upload, "history_upload.csv")
        spath = save_uploaded(seed_upload, "seed_upload.csv") if seed_upload is not None else None
        bar.progress(20, "Parsing history...")
        hist0 = read_history(hpath)
        if hist0.empty:
            raise ValueError("History parsed to zero usable rows. Check date/result columns and 4-digit results.")
        hist, audit = apply_exclusions(hist0, exclude_az_md=exclude_azmd)
        if hist.empty:
            raise ValueError("All history rows were removed or invalid after Step 0. Check AZ/MD exclusion and upload columns.")
        max_date = pd.to_datetime(hist["draw_date"], errors="coerce").max()
        if pd.isna(max_date):
            raise ValueError("No valid draw_date values after parsing.")
        hist_through = pd.to_datetime(history_through_in).strftime("%Y-%m-%d") if history_through_in.strip() else max_date.strftime("%Y-%m-%d")
        play_date = pd.to_datetime(play_date_in).strftime("%Y-%m-%d") if play_date_in.strip() else (pd.to_datetime(hist_through) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        bar.progress(55, "Deriving seed events...")
        events = derive_seed_events(hist, hist_through, play_date)
        seed_uploaded = False
        if spath is not None:
            seed_list = read_seed_list(spath)
            events = apply_seed_override(events, seed_list)
            seed_uploaded = True
        if events.empty:
            raise ValueError("No seed events were produced. Check stream/date alignment in history.")
        gap_days = (pd.to_datetime(play_date) - pd.to_datetime(hist_through)).days
        st.session_state.hist0 = hist0; st.session_state.hist = hist; st.session_state.exclusion_audit = audit; st.session_state.events = events
        st.session_state.meta = {"play_date": play_date, "history_through": hist_through, "seed_list_uploaded": seed_uploaded, "gap_days": gap_days}
        reset_after(0)
        set_status(0, "Complete")
        bar.progress(100, "Step 0 complete")
        st.rerun()
    except Exception:
        set_status(0, "Failed", traceback.format_exc())
failbox(0)
if st.session_state.events is not None:
    meta = st.session_state.meta
    c = st.columns(5)
    c[0].metric("Play date", meta.get("play_date",""))
    c[1].metric("History through", meta.get("history_through",""))
    c[2].metric("Gap days", meta.get("gap_days",""))
    c[3].metric("Seed streams", f"{len(st.session_state.events):,}")
    c[4].metric("Seed list override", "Yes" if meta.get("seed_list_uploaded") else "No")
    if int(meta.get("gap_days", 0)) > 1:
        st.warning("The play date is more than one day after HISTORY_THROUGH. Seeds can be overridden, but cadence/transition evidence remains stale.")
    tabs = st.tabs(["Seed rows", "Parsed history preview", "AZ/MD exclusion audit"])
    with tabs[0]: st.dataframe(first_cols(st.session_state.events, ["play_date","history_through","stream","seed","seed_member","seed_core","seed_structure","seed_sum_bucket"]), use_container_width=True, height=300)
    with tabs[1]: st.dataframe(st.session_state.hist.head(500), use_container_width=True, height=300)
    with tabs[2]: st.dataframe(st.session_state.exclusion_audit, use_container_width=True, height=200)

# Step 1
st.header("Step 1 — FULL120 / all 360 AABC members")
st.write("This step expands every seed stream into the full AABC universe: 120 cores × 3 members = 360 candidates per stream, with watched-8 only flagged for later—not used to shrink Step 1.")
if st.button("Run Step 1", type="primary", key="run1", disabled=st.session_state.events is None):
    try:
        set_status(1, "Running")
        bar = st.progress(0, "Loading profile/rule files...")
        prof = load_profiles(PROFILE_DIR)
        missing = [k for k, v in prof.items() if v.empty]
        if missing:
            st.warning(f"Some profile tables are empty/missing: {missing}")
        bar.progress(35, "Building FULL120 member universe and profile scores...")
        full = build_full_enumeration(st.session_state.hist, st.session_state.events, prof)
        st.session_state.full = full
        reset_after(1)
        set_status(1, "Complete")
        bar.progress(100, "Step 1 complete")
        st.rerun()
    except Exception:
        set_status(1, "Failed", traceback.format_exc())
failbox(1)
if st.session_state.full is not None:
    full = st.session_state.full
    c = st.columns(4)
    c[0].metric("Rows", f"{len(full):,}")
    c[1].metric("Streams", f"{full['stream'].nunique():,}")
    c[2].metric("Cores", f"{full['core'].nunique():,}")
    c[3].metric("Members", f"{full['member'].nunique():,}")
    st.dataframe(first_cols(full, ["play_date","stream","seed","core","member","is_watched8_core","profile_core_score","profile_final_member_score","major_support_count","all_support_count","core_rank_in_stream","member_rank_in_stream_core"]).head(1000), use_container_width=True, height=340)

# Step 2
st.header("Step 2 — Bucket evidence lab: transition x15 + mean/median labels")
st.write("This step builds the N47+3 stream gate, then passes a broad member-level evidence table into the corrected seed→member transition x15 overlay. It also adds row-count bucket labels so you can inspect average/mean and median systems before deleting anything in Step 3. It does not choke to 100 rows and does not hard-delete.")
if st.button("Run Step 2", type="primary", key="run2", disabled=st.session_state.full is None):
    try:
        set_status(2, "Running")
        bar = st.progress(0, "Building baseline N47+3 stream gate...")
        hist_through = st.session_state.meta.get("history_through")
        gate = build_stream_gate(st.session_state.full, hist=st.session_state.hist, history_through=hist_through, mode="baseline_n47")
        bar.progress(35, "Building broad Step 2 member evidence base...")
        step2_base = build_step2_candidate_base(st.session_state.full, gate, use_top=int(main_gate)+int(border_ct), step2_scope=step2_scope)
        q2 = step2_base.copy()
        bar.progress(65, "Applying corrected seed-to-member transition x15...")
        step2_raw = apply_step2_transition(step2_base, st.session_state.hist, hist_through, x=15)
        bucket_basis = step2_bucket_basis(step2_raw, step2_bucket_basis_name)
        step2, step2_core_counts, step2_stream_counts = add_rowcount_buckets(step2_raw, basis_df=bucket_basis)
        step2["step2_bucket_basis"] = step2_bucket_basis_name
        step2["step2_bucket_basis_rows"] = len(bucket_basis)
        st.session_state.gate = gate; st.session_state.q2 = q2; st.session_state.step2_base = step2_base; st.session_state.step2 = step2
        st.session_state.step2_core_counts = step2_core_counts; st.session_state.step2_stream_counts = step2_stream_counts
        reset_after(2)
        set_status(2, "Complete")
        bar.progress(100, "Step 2 complete")
        st.rerun()
    except Exception:
        set_status(2, "Failed", traceback.format_exc())
failbox(2)
if st.session_state.step2 is not None:
    c = st.columns(4)
    c[0].metric("Stream gate rows", f"{len(st.session_state.gate):,}")
    c[1].metric("Step 2 base rows", f"{len(st.session_state.step2_base):,}")
    c[2].metric("Step 2 rows", f"{len(st.session_state.step2):,}")
    c[3].metric("Members", f"{st.session_state.step2['member'].nunique():,}")
    st.caption(f"Active Step 2 scope: {step2_scope}. Bucket-count basis: {st.session_state.step2.get('step2_bucket_basis', pd.Series([step2_bucket_basis_name])).iloc[0]} using {int(st.session_state.step2.get('step2_bucket_basis_rows', pd.Series([0])).iloc[0]):,} rows. The bucket basis does NOT delete Step 2 rows.")
    try:
        std2, qual_preview = step2_handoff_diagnostics(st.session_state.step2)
        st.success("Step 2 handoff is ready. These bucketed member rows are available for Step 3 manual deletion.")
        hcols = st.columns(4)
        hcols[0].metric("Rows entering Step 3 source", f"{len(std2):,}")
        hcols[1].metric("Streams in Step 2", f"{std2['stream'].nunique():,}")
        hcols[2].metric("Cores in Step 2", f"{std2['core'].nunique():,}")
        hcols[3].metric("Default qualified rows", f"{int(qual_preview.loc[qual_preview['qualification_standard'].eq('major_ge4_and_aggressive'), 'rows_entering_step3_before_core_stream_methods'].iloc[0]):,}")
        with st.expander("Step 2 → Step 3 qualification preview", expanded=True):
            st.dataframe(qual_preview, use_container_width=True, hide_index=True)
    except Exception as e:
        st.error("Step 2 is not safe to hand off to Step 3. Rerun Step 2 in this V17 build.")
        st.code(str(e))
    tabs = st.tabs(["All Step 2 bucketed member rows", "Core average/median buckets", "Stream average/median buckets", "Bucket combo preview", "Rows in selected bucket", "Stream gate N47+3 audit", "Step 2 base rows"])
    with tabs[0]: st.dataframe(display_rows(st.session_state.step2), use_container_width=True, height=420)
    with tabs[1]: st.dataframe(st.session_state.step2_core_counts, use_container_width=True, height=340)
    with tabs[2]: st.dataframe(st.session_state.step2_stream_counts, use_container_width=True, height=340)
    with tabs[3]: st.dataframe(bucket_combo_preview(st.session_state.step2), use_container_width=True, height=420, hide_index=True)
    with tabs[4]:
        bucket_options = bucket_combo_preview(st.session_state.step2)["bucket_combo"].tolist()
        chosen_bucket = st.selectbox("Show exact Step 2 rows inside this bucket", bucket_options, key="step2_bucket_row_view") if bucket_options else "all_bucketed_rows"
        if chosen_bucket == "all_bucketed_rows":
            mask = pd.Series(True, index=st.session_state.step2.index)
        else:
            mask = st.session_state.step2.get(chosen_bucket, pd.Series(False, index=st.session_state.step2.index)).fillna(False).astype(bool)
        st.dataframe(display_rows(st.session_state.step2[mask]), use_container_width=True, height=420)
    with tabs[5]: st.dataframe(st.session_state.gate, use_container_width=True, height=340)
    with tabs[6]: st.dataframe(display_rows(st.session_state.step2_base), use_container_width=True, height=340)

# Step 3
st.header("Step 3 — Manual deletion / lock rows")
st.write("This is the manual decision point. Step 3 pulls the full bucketed Step 2 member rows. Presets are optional filters only; use all_rows / CORE_all / STREAM_all when you want to inspect/delete manually without an automatic method.")
if st.session_state.step2 is None:
    st.info("Step 3 has no rows yet because Step 2 has not been run in this build.")
else:
    try:
        st.dataframe(step2_handoff_summary(st.session_state.step2), use_container_width=True, hide_index=True)
    except Exception as e:
        st.error("Step 2 handoff check failed. Rerun Step 2 before Step 3.")
        st.code(str(e))
step3_disabled = st.session_state.step2 is None or (st.session_state.step2 is not None and len(st.session_state.step2) == 0)
if st.button("Run Step 3", type="primary", key="run3", disabled=step3_disabled):
    try:
        set_status(3, "Running")
        bar = st.progress(0, "Verifying Step 2 handoff...")
        std2, qual_preview = step2_handoff_diagnostics(st.session_state.step2)
        bar.progress(20, "Applying qualification standard...")
        q = standard_qualified(std2, qualification)
        if q.empty:
            st.session_state.q = q
            st.session_state.step3_candidate = q
            st.session_state.core_counts = pd.DataFrame()
            st.session_state.stream_counts = pd.DataFrame()
            st.session_state.step3_locked = None
            reset_after(3)
            set_status(3, "No qualified rows")
            raise ValueError(f"Selected qualification '{qualification}' produced 0 rows from {len(std2):,} Step 2 rows. See the Step 2→Step 3 preview and choose a standard with rows, or rerun Step 2 if the preview looks wrong. Preview:\n{qual_preview.to_string(index=False)}")
        bar.progress(45, f"Calculating core and stream mean/median buckets for {len(q):,} qualified rows...")
        cand, cc, sc = apply_methods(q, core_method, stream_method)
        if cand.empty:
            st.session_state.q = q; st.session_state.step3_candidate = cand; st.session_state.core_counts = cc; st.session_state.stream_counts = sc; st.session_state.step3_locked = None
            reset_after(3)
            set_status(3, "No candidate rows after selected core/stream method")
            raise ValueError(f"Qualification produced {len(q):,} rows, but core method '{core_method}' plus stream method '{stream_method}' produced 0 candidate rows. Change Step 3 methods or inspect the mean/median bucket tables.")
        st.session_state.q = q; st.session_state.step3_candidate = cand; st.session_state.core_counts = cc; st.session_state.stream_counts = sc; st.session_state.step3_locked = None
        reset_after(3)
        set_status(3, "Ready for manual keep/delete")
        bar.progress(100, "Step 3 candidate rows ready")
        st.rerun()
    except Exception:
        set_status(3, "Failed", traceback.format_exc())
failbox(3)
if st.session_state.step3_candidate is not None:
    cand = st.session_state.step3_candidate.copy()
    c = st.columns(5)
    c[0].metric("Qualified rows", f"{len(st.session_state.q):,}")
    c[1].metric("Candidate rows", f"{len(cand):,}")
    c[2].metric("Cores", f"{cand['core'].nunique() if 'core' in cand else 0:,}")
    c[3].metric("Streams", f"{cand['stream'].nunique() if 'stream' in cand else 0:,}")
    c[4].metric("Method", f"{core_method} / {stream_method}")
    tabs = st.tabs(["KEEP/DELETE rows", "Core mean/median", "Stream mean/median", "Qualified before methods", "Candidate rows"])
    with tabs[0]:
        st.warning("Uncheck rows to delete. Then click Apply Step 3 to lock rows. Step 4 is disabled until this is applied.")
        filter_cols = st.columns(3)
        streams = ["(all)"] + sorted(cand["stream"].dropna().astype(str).unique().tolist()) if "stream" in cand else ["(all)"]
        cores = ["(all)"] + sorted(cand["core"].dropna().astype(str).unique().tolist()) if "core" in cand else ["(all)"]
        members = ["(all)"] + sorted(cand["member"].dropna().astype(str).unique().tolist()) if "member" in cand else ["(all)"]
        fs = filter_cols[0].selectbox("Filter stream", streams, key="f_stream")
        fc = filter_cols[1].selectbox("Filter core", cores, key="f_core")
        fm = filter_cols[2].selectbox("Filter member", members, key="f_member")
        view = cand.copy()
        if fs != "(all)": view = view[view["stream"].astype(str).eq(fs)]
        if fc != "(all)": view = view[view["core"].astype(str).eq(fc)]
        if fm != "(all)": view = view[view["member"].astype(str).eq(fm)]
        edit = display_rows(view)
        edit.insert(0, "KEEP?", True)
        edited = st.data_editor(edit, use_container_width=True, height=520, hide_index=True, key="step3_editor", column_config={"KEEP?": st.column_config.CheckboxColumn("KEEP?", default=True)})
        kept_view = edited[edited["KEEP?"] == True].drop(columns=["KEEP?"], errors="ignore")
        st.metric("Rows checked KEEP in current filtered view", f"{len(kept_view):,}")
        if st.button("Apply Step 3 keep/delete and lock rows", type="primary", key="apply3"):
            key_cols = [x for x in ["candidate_rank","stream","seed","core","member","stream_gate_rank"] if x in cand.columns and x in kept_view.columns]
            if key_cols:
                # For filtered views, keep unfiltered rows untouched and apply keep/delete only inside current view.
                view_keys = view[key_cols].drop_duplicates()
                kept_keys = kept_view[key_cols].drop_duplicates()
                in_view = cand.merge(view_keys, on=key_cols, how="inner")
                not_view = cand.merge(view_keys, on=key_cols, how="left", indicator=True)
                not_view = not_view[not_view["_merge"].eq("left_only")].drop(columns=["_merge"])
                kept = in_view.merge(kept_keys, on=key_cols, how="inner")
                locked = pd.concat([not_view, kept], ignore_index=True)
            else:
                locked = kept_view.copy()
            st.session_state.step3_locked = locked.reset_index(drop=True)
            reset_after(3)
            set_status(3, "Complete")
            st.rerun()
    with tabs[1]: st.dataframe(st.session_state.core_counts, use_container_width=True, height=360)
    with tabs[2]: st.dataframe(st.session_state.stream_counts, use_container_width=True, height=360)
    with tabs[3]: st.dataframe(display_rows(st.session_state.q), use_container_width=True, height=360)
    with tabs[4]: st.dataframe(display_rows(cand), use_container_width=True, height=360)
if st.session_state.step3_locked is not None:
    st.success(f"Step 3 complete. Locked rows ready for Step 4: {len(st.session_state.step3_locked):,}")
    st.dataframe(display_rows(st.session_state.step3_locked), use_container_width=True, height=260)

# Step 4
st.header("Step 4 — N47+3 stream-gate split")
st.write("This step uses only the rows locked in Step 3. It separates N47 main stream rows from N+ stream-borderline ranks 48–50. These are stream-gate borderlines, not wide rescue rows.")
if st.button("Run Step 4", type="primary", key="run4", disabled=st.session_state.step3_locked is None):
    try:
        set_status(4, "Running")
        bar = st.progress(0, "Splitting locked Step 3 rows by stream-gate rank...")
        main, border, combined, full = playlist_from_locked(st.session_state.step3_locked, qualification, core_method, stream_method, int(main_gate), int(border_ct), include_borderline, int(main_limit))
        st.session_state.main = main; st.session_state.border = border; st.session_state.combined = combined; st.session_state.full_ranked = full
        reset_after(4)
        set_status(4, "Complete")
        bar.progress(100, "Step 4 complete")
        st.rerun()
    except Exception:
        set_status(4, "Failed", traceback.format_exc())
failbox(4)
if st.session_state.combined is not None:
    c = st.columns(4)
    c[0].metric("Main rows", f"{len(st.session_state.main):,}")
    c[1].metric("N+ borderline rows", f"{len(st.session_state.border):,}")
    c[2].metric("Combined printable", f"{len(st.session_state.combined):,}")
    c[3].metric("Full ranked after Step 3", f"{len(st.session_state.full_ranked):,}")
    tabs = st.tabs(["Combined printable playlist", "Main playlist", "N+ stream borderlines", "Full ranked falloff audit"])
    with tabs[0]: st.dataframe(display_playlist(st.session_state.combined), use_container_width=True, height=400)
    with tabs[1]: st.dataframe(display_playlist(st.session_state.main), use_container_width=True, height=340)
    with tabs[2]: st.dataframe(display_playlist(st.session_state.border), use_container_width=True, height=300)
    with tabs[3]: st.dataframe(display_playlist(st.session_state.full_ranked), use_container_width=True, height=340)

# Step 5
st.header("Step 5 — Save outputs and downloads")
st.write("This step saves exactly what you locked in Step 3 and split in Step 4. It does not recalculate earlier steps, so downloads should not change the run.")
if st.button("Run Step 5", type="primary", key="run5", disabled=st.session_state.combined is None):
    try:
        set_status(5, "Running")
        bar = st.progress(0, "Writing output files...")
        out, z = save_outputs()
        st.session_state.saved_dir = str(out)
        st.session_state.saved_zip = str(z)
        set_status(5, "Complete")
        bar.progress(100, "Step 5 complete")
        st.rerun()
    except Exception:
        set_status(5, "Failed", traceback.format_exc())
failbox(5)
if st.session_state.get("saved_dir"):
    st.success(f"Saved folder: {st.session_state.saved_dir}")
    z = Path(st.session_state.get("saved_zip", ""))
    if z.exists():
        st.download_button("Download full output ZIP", z.read_bytes(), file_name=z.name, mime="application/zip", key="zipdl")
    out = Path(st.session_state.saved_dir)
    for name in ["16_MAIN_PLUS_STREAM_BORDERLINE_PLAYLIST.txt", "16_MAIN_PLUS_STREAM_BORDERLINE_PLAYLIST.csv", "13_FULL_RANKED_PLAYLIST_SELECTED_METHOD.csv", "05_STEP2_CORRECTED_TRANSITION_X15_NO_HARD_DELETE.csv"]:
        p = out / name
        if p.exists():
            mime = "text/plain" if p.suffix.lower() == ".txt" else "text/csv"
            st.download_button(f"Download {name}", p.read_bytes(), file_name=name, mime=mime, key=f"dl_{name}")
