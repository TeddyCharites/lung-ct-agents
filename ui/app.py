"""Streamlit 2-column Radiology Demo UI for Lung CT Multi-Agent System."""

from __future__ import annotations

import os
from typing import Any

import httpx
import pandas as pd
import streamlit as st

API_BASE_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="Lung CT Multi-Agent Assistant",
    page_icon="🫁",
    layout="wide",
)


def _api_get(path: str, timeout: float = 30.0) -> httpx.Response:
    with httpx.Client(base_url=API_BASE_URL, timeout=timeout) as client:
        return client.get(path)


def _api_post(path: str, timeout: float = 120.0, **kwargs: Any) -> httpx.Response:
    with httpx.Client(base_url=API_BASE_URL, timeout=timeout) as client:
        return client.post(path, **kwargs)


def _load_study(study_id: str) -> dict[str, Any] | None:
    try:
        resp = _api_get(f"/studies/{study_id}")
        if resp.status_code == 200:
            return resp.json()
    except httpx.HTTPError as exc:
        st.error(f"Không kết nối được tới Backend API ({API_BASE_URL}): {exc}")
    return None


def main() -> None:
    st.title("Hệ Đa Tác Tử Hỗ Trợ Đọc Ảnh CT Phổi")
    st.caption("Kiến trúc 5 tầng: SimpleITK + MONAI 3D + Hybrid RAG + LangGraph Critic + Human-in-the-loop")

    if "active_study_id" not in st.session_state:
        st.session_state.active_study_id = None

    with st.sidebar:
        st.header("Quản lý Ca chụp")
        try:
            studies_resp = _api_get("/studies", timeout=10.0)
            studies = studies_resp.json() if studies_resp.status_code == 200 else []
        except httpx.HTTPError:
            studies = []
            st.warning(f"Backend chưa chạy tại {API_BASE_URL}")

        if studies:
            study_options = [s["study_id"] for s in studies]
            current_idx = (
                study_options.index(st.session_state.active_study_id)
                if st.session_state.active_study_id in study_options
                else 0
            )
            selected = st.selectbox("Chọn ca đã phân tích", options=study_options, index=current_idx)
            if st.button("Mở ca đã chọn", use_container_width=True):
                st.session_state.active_study_id = selected
            if st.session_state.active_study_id is None:
                st.session_state.active_study_id = selected

    left_col, right_col = st.columns([1, 1], gap="large")

    # =========================================================================
    # CỘT TRÁI: TẢI ẢNH CT, LÁT CẮT AXIAL + OVERLAY, BẢNG NỐT & BIỂU ĐỒ XƠ PHỔI
    # =========================================================================
    with left_col:
        st.subheader("1. Ảnh CT & Kết quả định lượng")

        c_ctx, c_risk = st.columns(2)
        with c_ctx:
            clinical_context = st.selectbox(
                "Ngữ cảnh lâm sàng",
                options=["screening", "incidental", "unknown"],
                index=0,
            )
        with c_risk:
            risk_level = st.selectbox(
                "Mức nguy cơ",
                options=["high", "low", "unknown"],
                index=0,
            )

        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            demo_clicked = st.button("Chạy ca mẫu (Demo Sample)", type="primary", use_container_width=True)
        with btn_col2:
            uploaded_file = st.file_uploader(
                "Tải lên CT (.nii, .nii.gz, .zip DICOM)",
                type=["nii", "gz", "zip"],
                label_visibility="collapsed",
            )

        if demo_clicked:
            with st.spinner("Đang sinh ảnh CT 3D mẫu và chạy pipeline đa tác tử trên GPU..."):
                resp = _api_post(
                    "/studies/demo-sample",
                    params={"clinical_context": clinical_context, "risk_level": risk_level},
                )
                if resp.status_code == 200:
                    data = resp.json()
                    st.session_state.active_study_id = data["study_id"]
                    st.success(f"Hoàn tất phân tích ca mẫu {data['study_id']}!")
                else:
                    st.error(f"Lỗi chạy ca mẫu: {resp.text}")

        if uploaded_file is not None:
            if st.button("Phân tích file CT vừa tải", use_container_width=True):
                with st.spinner("Đang tiền xử lý, suy luận 3D và soạn báo cáo nháp..."):
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
                    form = {"clinical_context": clinical_context, "risk_level": risk_level}
                    resp = _api_post("/studies", files=files, data=form)
                    if resp.status_code == 200:
                        data = resp.json()
                        st.session_state.active_study_id = data["study_id"]
                        st.success(f"Đã phân tích ca {data['study_id']}!")
                    else:
                        st.error(f"Lỗi phân tích: {resp.text}")

        study: dict[str, Any] | None = None
        if st.session_state.active_study_id:
            study = _load_study(st.session_state.active_study_id)

        if study:
            st.markdown("---")
            st.markdown(f"**Mã ca:** `{study['study_id']}` | **Trạng thái:** `{study['status']}`")

            # Axial Slice Viewer
            try:
                vol_resp = _api_get(f"/studies/{study['study_id']}/volume-info")
                if vol_resp.status_code == 200:
                    vol_info = vol_resp.json()
                    num_slices = max(1, int(vol_info["num_slices"]))
                    nodules = study.get("nodules") or []
                    default_slice = num_slices // 2
                    if nodules and len(nodules[0].get("center_mm") or []) == 3:
                        spacing_z = float(vol_info["spacing_xyz"][2]) or 1.0
                        default_slice = max(0, min(num_slices - 1, int(round(nodules[0]["center_mm"][2] / spacing_z))))

                    sl_col, ov_col = st.columns([3, 1])
                    with sl_col:
                        slice_idx = st.slider(
                            "Lát cắt trục ngang (Axial slice)",
                            min_value=0,
                            max_value=num_slices - 1,
                            value=default_slice,
                            key=f"slider_{study['study_id']}",
                        )
                    with ov_col:
                        show_overlay = st.checkbox("Overlay màu", value=True)

                    img_resp = _api_get(
                        f"/studies/{study['study_id']}/slice/{slice_idx}?overlay={str(show_overlay).lower()}"
                    )
                    if img_resp.status_code == 200:
                        st.image(
                            img_resp.content,
                            caption=f"Lát cắt Axial Z={slice_idx} (Xanh ngọc: Nốt phổi | Vàng/Đỏ cam: Xơ phổi)",
                            use_container_width=True,
                        )
            except httpx.HTTPError:
                st.info("Chưa có dữ liệu lát cắt CT 3D để hiển thị.")

            # Bảng thông số định lượng nốt phổi
            st.markdown("#### Bảng thông số nốt phổi 3D")
            nodules = study.get("nodules") or []
            if nodules:
                nodule_df = pd.DataFrame(nodules)
                st.dataframe(nodule_df, use_container_width=True, hide_index=True)
            else:
                st.info("Không ghi nhận nốt phổi vượt ngưỡng.")

            # Biểu đồ phần trăm xơ theo từng thùy phổi
            st.markdown("#### Định lượng xơ phổi theo 5 thùy (%)")
            fibrosis = study.get("fibrosis") or {}
            if fibrosis:
                m1, m2, m3 = st.columns(3)
                patterns = fibrosis.get("patterns") or {}
                m1.metric("Xơ toàn phổi", f"{fibrosis.get('percent_lung', 0.0)}%")
                m2.metric("Lưới / Tổ ong", f"{patterns.get('reticulation_honeycombing', 0.0)}%")
                m3.metric("Kính mờ (GGO)", f"{patterns.get('ground_glass', 0.0)}%")

                by_lobe = fibrosis.get("by_lobe") or {}
                if by_lobe:
                    lobe_df = pd.DataFrame(
                        {"Thùy phổi": list(by_lobe.keys()), "Tỷ lệ xơ (%)": list(by_lobe.values())}
                    ).set_index("Thùy phổi")
                    st.bar_chart(lobe_df)

    # =========================================================================
    # CỘT PHẢI: CRITIC AGENT, TRÍCH DẪN GUIDELINE, DUYỆT BÁO CÁO & CHAT QA
    # =========================================================================
    with right_col:
        st.subheader("2. Báo cáo Đa tác tử & Human-in-the-loop")

        if not study:
            st.info("Hãy tải ảnh CT hoặc nhấn **Chạy ca mẫu (Demo Sample)** ở cột trái để bắt đầu.")
            return

        # Trạng thái Critic Agent
        critic_issues = study.get("critic_issues") or []
        rev_count = study.get("revision_count", 0)
        if not critic_issues:
            st.success(f"Critic Lớp 1 & 2: Đạt chuẩn — Khớp 100% số liệu Vision (Số vòng sửa: {rev_count}).")
        else:
            st.warning(f"Critic phát hiện {len(critic_issues)} cảnh báo (Số vòng sửa: {rev_count}):")
            for issue in critic_issues:
                st.write(f"- {issue}")

        # Trích dẫn hướng dẫn y khoa
        with st.expander("Trích dẫn Hướng dẫn Y khoa (Lung-RADS / Fleischner / IPF)", expanded=True):
            hits = study.get("guideline_hits") or []
            if not hits:
                st.write("Chưa có trích dẫn.")
            for hit in hits:
                st.markdown(f"**{hit.get('citation', hit.get('source'))}** (Score: `{hit.get('score')}`)")
                st.write(hit.get("excerpt", ""))

        # Khung soạn thảo & Ký duyệt báo cáo (HITL)
        st.markdown("#### Chỉnh sửa & Phê duyệt Báo cáo (Human-in-the-loop)")
        draft_report = study.get("draft_report") or {}
        initial_md = draft_report.get("markdown", "")

        edited_md = st.text_area(
            "Nội dung báo cáo nháp (Markdown)",
            value=initial_md,
            height=260,
            key=f"report_editor_{study['study_id']}",
        )

        a_col1, a_col2 = st.columns(2)
        with a_col1:
            doctor_name = st.text_input("Bác sĩ ký duyệt", value=study.get("approved_by") or "BS. Nguyễn Văn A")
        with a_col2:
            approval_notes = st.text_input("Ghi chú kiểm toán", value=study.get("approval_notes") or "Đã đối chiếu lát cắt CT gốc.")

        if st.button("Phê duyệt báo cáo (Approve)", type="primary", use_container_width=True):
            resp = _api_post(
                f"/studies/{study['study_id']}/approve",
                json={
                    "approved_by": doctor_name,
                    "notes": approval_notes,
                    "edited_report": edited_md,
                },
            )
            if resp.status_code == 200:
                updated = resp.json()
                st.success(
                    f"Báo cáo đã chuyển sang trạng thái `{updated['status']}` bởi {updated['approved_by']} "
                    f"lúc {updated['approved_at']}."
                )
            else:
                st.error(f"Phê duyệt thất bại: {resp.text}")

        if study.get("status") == "approved":
            st.info(f"Đã duyệt bởi **{study.get('approved_by')}** lúc `{study.get('approved_at')}`.")

        # Khung Chat hỏi đáp trực tiếp về ca bệnh
        st.markdown("---")
        st.markdown("#### Hỏi đáp trực tiếp trên ca bệnh (QA Agent)")
        for turn in study.get("chat_history") or []:
            with st.chat_message("user" if turn["role"] == "physician" else "assistant"):
                st.write(turn["message"])

        question = st.text_input(
            "Đặt câu hỏi (ví dụ: Tại sao nốt này xếp Lung-RADS 4A?)",
            key=f"chat_input_{study['study_id']}",
        )
        if st.button("Gửi câu hỏi", use_container_width=True) and question.strip():
            chat_resp = _api_post(
                f"/studies/{study['study_id']}/chat",
                json={"question": question.strip()},
            )
            if chat_resp.status_code == 200:
                ans = chat_resp.json()
                st.chat_message("user").write(question.strip())
                st.chat_message("assistant").write(ans["answer"])
            else:
                st.error(f"Lỗi QA: {chat_resp.text}")


if __name__ == "__main__":
    main()
