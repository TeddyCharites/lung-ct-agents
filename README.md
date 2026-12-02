# Hệ Đa Tác Tử Hỗ Trợ Đọc Ảnh CT Phổi (Lung CT Multi-Agent System)

> **Hướng dẫn dành cho Google Antigravity / Coding Agents:** Tệp `README.md` này đóng vai trò là đặc tả kiến trúc chuẩn (Single Source of Truth) của dự án. Khi sinh mã nguồn, kiểm thử hoặc tái cấu trúc, bắt buộc tuân thủ cấu trúc thư mục, schema dữ liệu, ràng buộc phần cứng và quy tắc an toàn dưới đây.

---

## 1. Tổng quan & Mục tiêu Hệ thống
Hệ thống hỗ trợ bác sĩ chẩn đoán hình ảnh đọc phim CT ngực thông qua 3 nhiệm vụ chính:
1. **Phát hiện nốt phổi 3D:** Định vị tọa độ, đo đường kính (mm), thể tích ($\text{mm}^3$), phân loại mật độ và xác định thùy phổi.
2. **Phân đoạn & định lượng xơ phổi:** Tính tỷ lệ `%` thể tích tổn thương xơ hóa (lưới/tổ ong, kính mờ) trên toàn phổi và từng thùy phổi.
3. **Tra cứu hướng dẫn lâm sàng & Soạn báo cáo nháp:** Đối chiếu kết quả đo đạc với hướng dẫn **Lung-RADS**, **Fleischner 2017** và **IPF** qua hệ Hybrid RAG, kiểm tra chéo số liệu bằng **Critic Agent**, và xuất báo cáo nháp bắt buộc có bước **bác sĩ duyệt (Human-in-the-loop)**.

---

## 2. Cấu hình Phần cứng & Ràng buộc Môi trường (Local PC)
Hệ thống được thiết kế để phát triển và chạy demo trực tiếp trên máy trạm cá nhân:
* **OS & Môi trường:** Windows 11 + **WSL2 (Ubuntu 22.04)** kết nối qua IDE.
* **Lưu trữ (QUAN TRỌNG):** Toàn bộ mã nguồn, dữ liệu CT (`LUNA16`, `OSIC`), cache HuggingFace/MONAI và volume Docker/Qdrant **BẮT BUỘC đặt trên ổ `E:\`** (tuyệt đối không lưu dữ liệu nặng trên ổ `C:\`).
* **CPU & RAM:** Intel Core i5-12400F, 32GB RAM.
* **GPU:** NVIDIA GeForce **RTX 5060 (8GB VRAM)** — yêu cầu PyTorch hỗ trợ **CUDA 12.8+**.
* **Quy tắc tối ưu 8GB VRAM:**
  * Tầng tác tử LLM (`Supervisor`, `Guideline`, `Writer`, `Critic`) sử dụng **Cloud API** (Gemini / OpenAI / Qwen API), **không** chạy LLM local song song với mô hình 3D để tránh tràn VRAM.
  * Các mô hình Vision 3D (`RetinaNet 3D`, `nnU-Net`) bắt buộc bật Mixed Precision (`AMP`), `batch_size=1`, `patch_size` tối đa `[128, 128, 64]`, và giải phóng cache CUDA (`torch.cuda.empty_cache()`) giữa các bước suy luận.

---

## 3. Kiến trúc 5 Tầng & Luồng Đa Tác Tử

```text
[Tầng Giao Diện: Streamlit / Gradio]
               │
[Tầng Dịch Vụ: FastAPI + Background Worker + Ẩn danh DICOM]
               │
[Tầng Điều Phối Đa Tác Tử: LangGraph]
   Supervisor ──► Vision Agent ──► Guideline Agent ──► Writer Agent ◄──► Critic Agent
                                                             │ (Tối đa 2 vòng sửa)
                                                     [Human-in-the-loop]
               │ (Gọi công cụ qua MCP Protocol)
[Tầng Công Cụ: MCP Server]
   ├── preprocess_ct (SimpleITK, lungmask)
   ├── detect_nodules (MONAI RetinaNet 3D)
   ├── segment_fibrosis (nnU-Net v2)
   └── search_guidelines (Hybrid RAG: BM25 + bge-m3 + RRF + Reranker)
               │
[Tầng Dữ Liệu: SQLite/PostgreSQL + Local Storage/MinIO + Qdrant Local]
```

### Quy tắc bất biến trong thiết kế (System Invariants):
1. **Không tự bịa số liệu:** Các tác tử LLM không bao giờ đọc ảnh trực tiếp hay tự ước lượng kích thước. Mọi số liệu chỉ được lấy từ JSON đầu ra của công cụ Vision.
2. **Critic 2 lớp:**
   * *Lớp 1 (Rule-based Python):* Trích xuất toàn bộ con số trong báo cáo nháp và đối chiếu với JSON của công cụ (sai số cho phép `±0.1`).
   * *Lớp 2 (LLM Judge):* Kiểm tra tính đầy đủ của trích dẫn `[Tên tài liệu, Mục, Trang]`, ngôn ngữ thận trọng (không khẳng định chẩn đoán thay bác sĩ) và có mục giới hạn.
3. **Human-in-the-loop:** Đồ thị LangGraph dừng tại nút `human_review` (`status="awaiting_review"`) và chỉ chuyển sang `approved` khi nhận tín hiệu xác nhận từ API của bác sĩ.

---

## 4. Cấu trúc Thư mục Dự án

```text
lung-ct-agents/
├── data/                    # Script tải và tiền xử lý dữ liệu (không commit file ảnh nặng)
├── configs/                 # Cấu hình YAML cho mô hình, ngưỡng HU, RAG và đường dẫn ổ E:
├── vision/
│   ├── preprocess/          # Đọc DICOM/NIfTI, ẩn danh PS3.15, resample 1mm, tách thùy lungmask
│   ├── nodule_detection/    # MONAI RetinaNet 3D: train, infer, tính FROC/CPM
│   └── fibrosis_seg/        # nnU-Net v2: infer, tính % thể tích xơ toàn phổi & theo 5 thùy
├── rag/                     # Chunking PDF hướng dẫn, BM25, Qdrant (bge-m3), RRF, reranker
├── mcp_server/              # Đóng gói 4 công cụ Vision & RAG thành MCP Server chuẩn
├── agents/
│   ├── graph.py             # Định nghĩa CaseState và đồ thị LangGraph
│   ├── supervisor.py        # Điều phối full_read, qa, follow_up
│   ├── vision.py            # Gọi công cụ Vision qua MCP
│   ├── guideline.py         # Truy vấn hướng dẫn Lung-RADS / Fleischner / IPF
│   ├── writer.py            # Sinh báo cáo nháp theo JSON/Markdown schema cố định
│   ├── critic.py            # Kiểm tra cứng số liệu bằng code + chấm tiêu chí LLM
│   └── prompts/             # System prompt có đánh phiên bản (v1, v2...)
├── api/                     # FastAPI endpoints, SQLAlchemy models, background tasks
├── ui/                      # Giao diện Streamlit/Gradio (upload, xem lát cắt phủ mask, duyệt)
├── eval/                    # Script chạy thực nghiệm TN1–TN5 (FROC, Dice, Recall@3, Critic)
├── tests/                   # Unit tests (đặc biệt test lớp Critic Lớp 1)
├── docker-compose.yml       # (Tùy chọn) PostgreSQL, MinIO, Qdrant
├── requirements.txt
└── README.md
```

---

## 5. Chuẩn Dữ Liệu Dùng Chung (Schemas)

### 5.1. `CaseState` (LangGraph State)
```python
from typing import TypedDict, Literal

class CaseState(TypedDict):
    study_id: str
    clinical_context: Literal["screening", "incidental", "unknown"]
    risk_level: Literal["low", "high", "unknown"]
    task: Literal["full_read", "qa", "follow_up"]
    question: str | None
    preprocess: dict | None        # spacing, lung_volume_ml, paths
    nodules: list[dict]            # đầu ra detect_nodules
    fibrosis: dict | None          # đầu ra segment_fibrosis
    guideline_hits: list[dict]     # đoạn trích dẫn + nguồn
    draft_report: dict | None
    critic_issues: list[str]
    revision_count: int
    status: Literal["processing", "awaiting_review", "approved", "failed"]
```

### 5.2. Định dạng JSON Đầu ra từ Công cụ Vision
```json
{
  "study_id": "CT-000123",
  "model_versions": {"nodule": "retinanet3d-monai-v1", "fibrosis": "nnunet-ild-v1"},
  "nodules": [
    {
      "id": 1,
      "center_mm": [112.4, 87.0, 203.5],
      "diameter_mm": 8.2,
      "volume_mm3": 289.0,
      "density": "solid",
      "lobe": "RUL",
      "confidence": 0.91
    }
  ],
  "fibrosis": {
    "percent_lung": 18.4,
    "by_lobe": {"RUL": 6.1, "RML": 9.8, "RLL": 31.2, "LUL": 7.5, "LLL": 29.0},
    "patterns": {"reticulation_honeycombing": 12.7, "ground_glass": 5.7}
  },
  "warnings": []
}
```

---

## 6. Hướng dẫn Cài đặt & Khởi chạy Nhanh (Trên WSL2 / Ổ E:)

```bash
# 1. Di chuyển sang thư mục dự án trên ổ E: (trong WSL2)
cd /mnt/e/projects/lung-ct-agents

# 2. Tạo môi trường ảo và cài PyTorch hỗ trợ CUDA 12.8 cho RTX 5060
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 3. Cài đặt các thư viện lõi của hệ thống
pip install monai nibabel SimpleITK pydicom lungmask nnunetv2 \
            langgraph langchain-core mcp qdrant-client rank-bm25 \
            sentence-transformers fastapi uvicorn streamlit pydantic

# 4. Thiết lập biến môi trường (tạo file .env từ mẫu)
# Cần cấu hình: LLM_API_KEY, DATA_DIR=/mnt/e/lung_ct_data, HF_HOME=/mnt/e/hf_cache

# 5. Chạy kiểm thử đơn vị (xác nhận toàn bộ module hoạt động)
.venv/bin/pytest -v

# 6. Chạy đánh giá thực nghiệm tổng hợp (Critic, Lung-RADS, độ trễ RTX 5060)
.venv/bin/python -m eval.evaluate

# 7. Khởi chạy cả Backend FastAPI + Giao diện Streamlit bằng 1 lệnh duy nhất
bash -c 'trap "kill 0" EXIT; .venv/bin/uvicorn api.main:app --port 8000 & .venv/bin/streamlit run ui/app.py --server.port 8501'

# (Hoặc chạy tách 2 terminal riêng biệt)
.venv/bin/uvicorn api.main:app --reload --port 8000
.venv/bin/streamlit run ui/app.py --server.port 8501
```

---

## 7. Lộ trình Triển khai Từng Bước cho Antigravity
Khi giao việc cho các tác tử lập trình trong Antigravity, thực hiện tuần tự theo 4 giai đoạn:
* **Giai đoạn 1 (Khung & Schema):** Tạo toàn bộ cấu trúc thư mục, `configs/settings.py`, `agents/graph.py` (`CaseState`) và bộ mock data JSON chuẩn.
* **Giai đoạn 2 (Đa tác tử & Critic):** Viết `mcp_server/`, `agents/` và hoàn thiện **Critic Lớp 1** (kiểm tra số liệu cứng). Chạy `pytest` để xác nhận Critic bắt được lỗi sai số liệu.
* **Giai đoạn 3 (Vision & RAG):** Tích hợp `preprocess_ct`, trọng số tiền huấn luyện MONAI `lung_nodule_ct_detection`, tính toán định lượng xơ phổi và kho Qdrant local nạp PDF Lung-RADS/Fleischner/IPF.
* **Giai đoạn 4 (API, UI & Đánh giá):** Hoàn thiện FastAPI (`POST /studies`, `POST /studies/{id}/report/approve`, `POST /studies/{id}/chat`), giao diện Streamlit hiển thị lát cắt CT phủ mask và chạy script thực nghiệm trong `eval/`.