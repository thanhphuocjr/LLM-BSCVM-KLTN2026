# LLM-BSCVM: kiểm toán và sửa lỗ hổng Smart Contract end-to-end

Hệ thống kiểm toán hợp đồng thông minh Solidity, phát triển từ khung **LLM-BSCVM** ([arXiv:2505.17416](https://arxiv.org/abs/2505.17416)) trong khoá luận tốt nghiệp năm 2026. Một lần chạy gồm các bước: tìm lỗ hổng, thẩm định từng phát hiện, chấm điểm rủi ro theo CVSS, sinh bản vá, kiểm chứng bản vá và xuất báo cáo kiểm toán dạng Markdown, HTML hoặc PDF.

- **Bộ phát hiện:** Qwen2.5-Coder-14B-Instruct tinh chỉnh bằng QLoRA, phân loại từng hàm là an toàn hay có lỗ hổng, ngưỡng 0,70.
- **Các tác tử Advisor, Assessor và Fixer:** dùng chung mô hình Qwen2.5-Coder-14B với adapter được tắt, chạy trên GPU server riêng hoặc trên Kaggle.
- **Kiểm chứng tất định:** bản vá phải qua biên dịch `solc`, Slither, kênh phân tích tĩnh, so sánh AST và được bộ phát hiện chấm lại.
- **Giao diện:** web app FastAPI tại `webapp/` và CLI `python -m E2E.run`.

| Tài nguyên | Liên kết |
|---|---|
| Mã nguồn hệ thống | repo này |
| Thực nghiệm chọn mô hình: script, log huấn luyện, kết quả chạy hệ thống, đánh giá giám khảo | [thanhphuocjr/Experience_KLTN2026](https://github.com/thanhphuocjr/Experience_KLTN2026) |
| Toàn bộ dữ liệu: tập huấn luyện, kho tri thức, tập chấm giám khảo, hợp đồng SmartBugs-Wild | [ntpjr/SmartContractDataset_KLTN2026](https://huggingface.co/datasets/ntpjr/SmartContractDataset_KLTN2026) |

---

## Kết quả nổi bật

| Hạng mục | Kết quả |
|---|---|
| Phát hiện trên toàn tập kiểm tra 1.049 hàm | Macro-F1 **0,893**, độ chính xác 0,895 |
| Phát hiện trên dữ liệu thực tế DAppSCAN và iAudit, 549 hàm | Macro-F1 **0,786** |
| Phát hiện trên iAudit, cùng nguồn Solodit với bài báo gốc | độ chính xác 0,899, so với 0,911 của LLM-BSCVM |
| Chạy trên SmartBugs-Wild | 2.374 hợp đồng, không hợp đồng nào gặp sự cố; 2.628 hàm được vá |
| Hàm có lỗ hổng thật đã an toàn sau hai lượt sửa | **75,8%**, tức 1.438 trên 1.897 hàm |
| Hợp đồng có lỗ hổng thật đã an toàn ở mọi hàm | **64,6%**, so với khoảng 21% LLM-BSCVM báo cáo |

---

## 1. Kiến trúc

```mermaid
flowchart TB
    SOL[/"Hợp đồng .sol"/] --> P0["Tách hàm: code unit + SHA-256"]

    subgraph KENH["Ba kênh phát hiện"]
        direction LR
        A["1A · Phân tích tĩnh<br/>bộ luật + tín hiệu SWC + Slither"]
        B["1B · RAG<br/>truy hồi 11.869 ca lỗi"]
        C["1C · Detector Qwen v13<br/>P(vulnerable) mỗi hàm"]
    end

    P0 --> A & B & C
    A & B & C --> F{{"Hợp nhất theo từng phát hiện"}}

    subgraph AGENT["Tác tử LLM: Qwen2.5-Coder-14B"]
        direction LR
        AD["2 · Advisor<br/>thẩm định, nguyên nhân"] --> AS["3 · Assessor<br/>CVSS v3.1"] --> FX["4 · Fixer<br/>vá từng hàm"]
    end

    F --> AD
    FX --> V["5 · Verifier<br/>solc + Slither + static + AST + detector chấm lại"]
    V -- "chưa đạt: phản hồi, tối đa 2 lượt" --> FX
    V --> R["6 · Reporter: Markdown / HTML / PDF"]

    KB[("Kho tri thức<br/>37 loại SWC")] -.-> B & AD & AS & FX
```

| Bước | Vai trò | Mã nguồn |
|---|---|---|
| Tách hàm | tách hợp đồng thành các hàm, băm SHA-256 mã nguồn | `E2E/phase0_parsing/code_units.py` |
| 1A Phân tích tĩnh | luật regex và AST, cổng tín hiệu SWC, Slither | `E2E/phase1a_static/static_runner.py` |
| 1B RAG | độ giống với 11.869 ca lỗi đã biết, gán lớp theo ca gần nhất | `E2E/phase1b_rag/rag_runner.py` |
| 1C Detector | Qwen v13 chấm xác suất có lỗ hổng cho từng hàm | `E2E/phase1c_detector/detector.py` |
| Hợp nhất | gộp ba kênh theo từng phát hiện qua sigmoid, xử lý riêng hàm chỉ detector báo | `E2E/phase1_fusion/fusion.py` |
| 2 Advisor | giữ hoặc loại phát hiện, nêu nguyên nhân và hướng sửa | `E2E/phase2_advisor/` |
| 3 Assessor | LLM chọn chỉ số CVSS v3.1, điểm tính bằng công thức chuẩn | `E2E/phase3_assessor/` |
| 4 Fixer | vá từng hàm, tra hai ca sửa lỗi gần nhất của chính hàm đó | `E2E/phase4_fixer/fixer.py` |
| 5 Verifier | kiểm chứng mỗi bản vá trong vòng sửa, tối đa 2 lượt, chọn bản vá tốt nhất | `E2E/phase5_verifier/verifier.py` |
| 6 Reporter | xuất báo cáo Markdown, HTML, PDF | `E2E/phase6_reporter/report.py` |

Phân tích tĩnh, RAG, biên dịch và Slither chạy trên máy local; detector và các tác tử chạy trên GPU server. Kho tri thức nạp registry, các ca lỗi và ma trận TF-IDF một lần trong `E2E/common/knowledge_base.py` rồi dùng chung cho các bước 1B, 2, 3 và 4.

Điều phối: `pipeline/orchestrator.py` chạy bước tách hàm, 1A và 1B trên máy local rồi ghi `request.json`. Sau đó `pipeline/gpu_pipeline.py` chạy từ 1C tới 5: mô hình gọi qua GPU server, còn biên dịch, Slither và AST chạy trên máy local. Cuối cùng orchestrator hợp nhất kết quả, ghi kết luận kiểm chứng của bản vá tốt nhất và xuất báo cáo.

Mỗi lần kiểm toán ghi vào `data/results/audit_runs/<run_id>/`:

- kết quả từng bước: `phase0_input.json`, `phase1a_static.json`, `phase1b_rag.json`, `request.json`, `server_result.json`, `phase1_fused.json`, `phase2_advisor.json`, `phase3_assessor.json`, `phase4_fixer.json`, `phase5_fixed_static.json`, `phase5_verification.json`;
- báo cáo `phase6_audit_report.{md,html,pdf}` và `manifest.json`.

Ngữ nghĩa kết quả:

- Kết luận `Safe` chỉ được đưa ra khi mọi kênh bắt buộc đã chạy xong và detector chấm được mọi hàm. Nếu thiếu hoặc lỗi, kết luận là `Inconclusive`.
- `manifest.status=complete` chỉ có nghĩa mọi bước đã chạy. Bản vá có được chấp nhận hay không xem ở `phase5_verification.json`, trường `overall_verdict`.

---

## 2. Kết quả thực nghiệm

Số liệu dưới đây trùng với Chương 4 của khoá luận. Log, script và bảng tính gốc nằm ở repo [Experience_KLTN2026](https://github.com/thanhphuocjr/Experience_KLTN2026).

### 2.1 Dữ liệu

Bộ dữ liệu mức hàm gồm 10.356 hàm, chia theo cụm để các hàm gần giống nhau không nằm cùng lúc ở tập huấn luyện và tập kiểm tra. Mỗi ô ghi số hàm an toàn / có lỗ hổng.

| Nguồn | Huấn luyện | Kiểm định | Kiểm tra | Tổng |
|---|---:|---:|---:|---:|
| DAppSCAN | 1.317 / 915 | 127 / 63 | 143 / 80 | 2.645 |
| iAudit | 1.325 / 1.089 | 211 / 160 | 197 / 129 | 3.111 |
| Dữ liệu tổng hợp Kaggle | 1.800 / 1.800 | 250 / 250 | 250 / 250 | 4.600 |
| **Tổng** | 4.442 / 3.804 | 588 / 473 | 590 / 459 | **10.356** |

Kho tri thức gồm 11.869 ca lỗ hổng phủ đủ 37 loại SWC, trong đó 11.120 ca có mã đã sửa.

### 2.2 Chọn mô hình nền

**Sàng lọc.** Năm mô hình được tinh chỉnh với cùng một kịch bản trên một nửa DAppSCAN, gồm 1.116 hàm huấn luyện, 96 hàm kiểm định và 112 hàm kiểm tra.

<p align="center"><img src="assets/charts/screening_models.svg" alt="Macro-F1 của năm mô hình ở giai đoạn sàng lọc: Qwen2.5-Coder-14B 0,607, CodeLlama-13B 0,569, CodeBERT 0,558, CodeT5 0,538, CodeLlama-7B 0,526" width="760"></p>

**Huấn luyện đầy đủ.** Hai mô hình dẫn đầu được tinh chỉnh bằng QLoRA trên toàn bộ 10.356 hàm. Cả hai dùng adapter rank 64 trên bảy phép chiếu, độ dài tối đa 1.024 token và tối đa 10 epoch. Ngưỡng được chọn trên tập kiểm định.

| Mô hình | Macro-F1 toàn tập kiểm tra | Macro-F1 dữ liệu thực tế | Ngưỡng |
|---|---:|---:|---:|
| CodeLlama-13B | 0,888 | 0,776 | 0,525 |
| **Qwen2.5-Coder-14B** | **0,893** | **0,786** | 0,70 |

Qwen2.5-Coder-14B được chọn vì dẫn đầu ở cả hai giai đoạn và cao hơn trên phần dữ liệu thực tế.

### 2.3 Bộ phát hiện Qwen2.5-Coder-14B v13

<p align="center"><img src="assets/charts/training_curve.svg" alt="Macro-F1 kiểm định tăng từ 0,859 ở epoch 1 lên 0,913 ở epoch 7 rồi đi ngang" width="760"></p>

Checkpoint ở epoch 7 được giữ lại. Quét ngưỡng trên tập kiểm định cho ngưỡng 0,70. Toàn bộ quá trình huấn luyện mất khoảng 12 giờ 44 phút trên hai GPU RTX 4070 Ti SUPER 16 GB.

<p align="center"><img src="assets/charts/detector_by_source.svg" alt="Macro-F1 theo nguồn: toàn tập 0,893, dữ liệu thực tế 0,786, iAudit 0,893, DAppSCAN 0,624, dữ liệu tổng hợp 1,000" width="760"></p>

| Tập con | Số hàm | Độ chính xác | Macro-F1 |
|---|---:|---:|---:|
| Toàn bộ tập kiểm tra | 1.049 | 0,895 | 0,893 |
| DAppSCAN | 223 | 0,655 | 0,624 |
| iAudit | 326 | 0,899 | 0,893 |
| Dữ liệu tổng hợp | 500 | 1,000 | 1,000 |
| **Dữ liệu thực tế** | **549** | **0,800** | **0,786** |

Trên toàn tập kiểm tra, mô hình nhận đúng 399 trong 459 hàm có lỗ hổng và 540 trong 590 hàm an toàn. Con số đại diện cho năng lực thật là 0,786 trên dữ liệu thực tế, vì dữ liệu tổng hợp sinh từ ít khuôn mẫu nên dễ.

### 2.4 Sửa lỗ hổng trên SmartBugs-Wild

Hệ thống chạy trên 2.374 hợp đồng lấy tuần tự từ SmartBugs-Wild, một tập dữ liệu không có trong dữ liệu huấn luyện và không có nhãn. Trong 2.628 hàm được vá, 1.897 hàm có lỗ hổng thật. Mỗi bản vá được Claude chấm với vai trò giám khảo.

<p align="center"><img src="assets/charts/fixer_rounds.svg" alt="Hàm an toàn tăng từ 66,7% sau lượt thứ nhất lên 75,8% sau hai lượt" width="760"></p>

| Trạng thái của 1.897 hàm có lỗ hổng thật | Sau lượt thứ nhất | Sau hai lượt |
|---|---:|---:|
| **An toàn** | **1.265 (66,7%)** | **1.438 (75,8%)** |
| Khắc phục một phần | 299 (15,8%) | 199 (10,5%) |
| Chưa khắc phục | 315 (16,6%) | 241 (12,7%) |
| Đã khắc phục nhưng sinh lỗ hổng mới | 18 (0,9%) | 11 (0,6%) |
| Được xác định lại là báo động giả | | 8 (0,4%) |

Ở mức hợp đồng, 592 trong 917 hợp đồng có lỗ hổng thật, tức 64,6%, đã an toàn ở mọi hàm sau hai lượt, so với 51,5% sau lượt thứ nhất.

<p align="center"><img src="assets/charts/fix_by_type.svg" alt="Tỉ lệ hàm an toàn theo loại lỗ hổng, từ 96,4% với vi phạm assert tới 31,2% với rút ETH không được bảo vệ" width="760"></p>

Fixer làm tốt với các lỗ hổng sửa được ngay trong thân hàm. Các lỗ hổng mà cách sửa phụ thuộc vào thiết kế của cả hợp đồng chỉ đạt từ 31% tới 36%.

**Độ tin cậy của giám khảo.** Khi chấm mù 640 hàm có nhãn của tập kiểm tra Solodit, Claude đạt độ chính xác 66,9%, precision của lớp có lỗ hổng 86,7% và recall 45,5%. Kết luận có lỗ hổng của giám khảo khá đáng tin, nhưng giám khảo có xu hướng bỏ sót, nên các con số sửa lỗi ở trên chỉ mang tính tham khảo và chưa thay thế được việc kiểm tra thủ công.

### 2.5 So sánh với LLM-BSCVM

| Tiêu chí | LLM-BSCVM | Hệ thống này |
|---|---|---|
| Mô hình | CodeLlama-13B tinh chỉnh LoRA, GPT-4 làm giám khảo | Qwen2.5-Coder-14B mã nguồn mở cho mọi bước |
| Dữ liệu đánh giá phát hiện | một tập TrustLLM từ Solodit, không mô tả cách chia | 1.049 hàm từ ba nguồn, chia theo cụm, báo cáo riêng từng nguồn |
| Kết quả trên dữ liệu Solodit | độ chính xác 0,911 | độ chính xác 0,899 trên iAudit |
| Kết quả trên dữ liệu khác | không báo cáo | 0,624 trên DAppSCAN, 0,786 trên dữ liệu thực tế |
| Mức rủi ro | do mô hình đưa ra | điểm CVSS v3.1 tính bằng công thức chuẩn |
| Chấp nhận bản vá | theo đánh giá của GPT-4 | qua biên dịch, Slither, phân tích tĩnh, so sánh AST |
| Kết quả sửa lỗ hổng | khoảng 21% hợp đồng đạt | 64,6% hợp đồng có lỗ hổng thật đã an toàn ở mọi hàm |

Hai hệ thống không được đo trên cùng tập dữ liệu và cùng giám khảo, nên chênh lệch về con số chỉ mang tính tham khảo.

---

## 3. Báo cáo kiểm toán mẫu

Báo cáo của hợp đồng `demo_contracts/VulnerableBank.sol`. Hệ thống phát hiện lỗi tái nhập SWC-107 ở hàm `withdraw`, chấm CVSS 9,1 mức Critical, rồi vá bằng cách đưa lệnh cập nhật số dư lên trước lời gọi ra ngoài. Bản vá qua được biên dịch, Slither, phân tích tĩnh và bộ phát hiện.

<table>
  <tr>
    <td width="33%"><img src="assets/report/report_p1_tong_quan.png" alt="Trang 1 của báo cáo: thông tin hợp đồng, tóm tắt và trạng thái các bước"></td>
    <td width="33%"><img src="assets/report/report_p3_phan_tich.png" alt="Trang 3 của báo cáo: phân tích lỗi tái nhập, CVSS và mã trước, sau khi sửa"></td>
    <td width="33%"><img src="assets/report/report_p4_kiem_chung.png" alt="Trang 4 của báo cáo: kết quả kiểm chứng bản vá và khuyến nghị"></td>
  </tr>
  <tr>
    <td align="center">Thông tin hợp đồng và trạng thái các bước</td>
    <td align="center">Phân tích lỗ hổng và bản vá</td>
    <td align="center">Kết quả kiểm chứng</td>
  </tr>
</table>

---

## 4. Cấu trúc thư mục

```text
RAG/
├── README.md, requirements.txt, .env.example
├── assets/                hình trong README: biểu đồ kết quả, ảnh báo cáo mẫu
├── scripts/               các lệnh chạy, gọi được từ bất kỳ thư mục nào
│   ├── run_webapp.sh      chạy web app tại http://127.0.0.1:8080
│   ├── gpu_server.sh      điều khiển GPU server: start | stop | status | logs | deploy | pull
│   └── kaggle_server.py   chạy GPU server trên Kaggle
│
├── E2E/                   toàn bộ code chạy trên máy local, dạng package Python
│   ├── config.py          nơi duy nhất khai báo đường dẫn, ngưỡng, trọng số, số lần gọi LLM
│   ├── run.py             CLI: python -m E2E.run <file.sol>
│   ├── pipeline/          orchestrator.py điều phối toàn bộ, gpu_pipeline.py chạy từ 1C tới 5
│   ├── phase0_parsing/    tách hàm (code_units.py), ngữ cảnh hợp đồng cho prompt (contract_context.py)
│   ├── phase1a_static/    static_analyzer.py (bộ luật), swc_signals.py (cổng tín hiệu SWC), static_runner.py (+ Slither)
│   ├── phase1b_rag/       build_knowledge_base.py (xây kho tri thức), retriever.py (TF-IDF), rag_runner.py
│   ├── phase1c_detector/  detector.py: gọi Qwen v13 chấm từng hàm
│   ├── phase1_fusion/     fusion.py + fusion_calibration.json
│   ├── phase2_advisor/    advisor.py (prompt + LLM), advisor_phase.py (thẩm định giữ hoặc loại)
│   ├── phase3_assessor/   assessor.py (CVSS v3.1), assessor_phase.py
│   ├── phase4_fixer/      fixer.py (prompt + ca tri thức của hàm), patching.py (tách và ghép bản vá)
│   ├── phase5_verifier/   verifier.py, tool_matrix.py (compile + Slither), behavior_verifier.py (AST)
│   ├── phase6_reporter/   report.py (MD/HTML/PDF), vulnerability_reference.py
│   └── common/            knowledge_base.py, swc.py, gpu_client.py, security_tools.py, solc.py, regex_patterns.py, ...
│
├── gpu_server/            code chạy trên GPU server
│   ├── train_qwen25_v13.py, run_train.sh, setup.sh       huấn luyện detector v13
│   └── serve_v13_api.py, service.sh, kaggle_kernel.py    API /health, /detect, /generate
│
├── webapp/                app.py (FastAPI) + static/ (giao diện)
├── demo_contracts/        VulnerableBank, SafeBank, AccessControl: dùng cho web app, CLI và test
├── tests/                 104 unit test và integration test
├── data/                  (local) dataset và kết quả chạy, xem data/README.md
├── models/                (local) adapter LoRA qwen25-v13-14b-detector-final + threshold_config.json
└── docs/                  (local) bài báo LLM-BSCVM
```

Các mục *(local)* nằm trong `.gitignore` và chỉ có trên máy phát triển. Riêng `data/README.md` và `data/data_manifest.json` được đẩy lên. Dữ liệu có thể tải lại từ [Hugging Face](https://huggingface.co/datasets/ntpjr/SmartContractDataset_KLTN2026).

---

## 5. Cài đặt

```bash
python3.12 -m venv .venv
```

```bash
.venv/bin/python -m pip install -r requirements.txt
```

```bash
cp .env.example .env
```

Trong `.env`, điền `SERVER_GPU_URL` của GPU server, hoặc chạy `scripts/kaggle_server.py setup` nếu dùng Kaggle.

Công cụ ngoài cần cài: `solc-select` cùng các bản `solc` cần dùng, và `slither-analyzer`.

> Không bọc `.venv/bin/python` bằng `timeout` hoặc `gtimeout`: binary x86_64 làm Python chạy sai kiến trúc và gây lỗi `pydantic_core`.

### Bước xây dựng offline

| Bước | Lệnh | Đầu vào → đầu ra |
|---|---|---|
| Xây kho tri thức | `.venv/bin/python -m E2E.phase1b_rag.build_knowledge_base` | `data/knowledge_base/source/` → `built/`, tất định từng byte |
| Huấn luyện detector | trên server: `cd ~/server_train && bash setup.sh && bash run_train.sh` | `data/detector_dataset/` → adapter v13; `./scripts/gpu_server.sh pull` kéo về `models/` |

---

## 6. Chạy

**GPU server riêng**

```bash
./scripts/gpu_server.sh start | stop | status | logs
```

```bash
./scripts/gpu_server.sh deploy
```

`deploy` đẩy `gpu_server/` và dataset lên server, rồi khởi động lại. Địa chỉ server lấy từ biến `SERVER_IP`.

**GPU server trên Kaggle.** Cùng `serve_v13_api.py`, chạy trên hai GPU T4 của Kaggle và được điều khiển hoàn toàn từ máy local. Máy local gọi qua tunnel bằng `SERVER_GPU_URL` và `SERVER_GPU_API_KEY` trong `.env`.

```bash
.venv/bin/python scripts/kaggle_server.py upload
```

```bash
.venv/bin/python scripts/kaggle_server.py start --cloudflare
```

```bash
.venv/bin/python scripts/kaggle_server.py status | check | url | logs --follow | stop | quota
```

- `upload` chỉ cần chạy một lần để đưa adapter v13 lên một dataset Kaggle riêng tư.
- `start --cloudflare` không cần tài khoản và tự ghi URL mới vào `.env`. Nếu muốn domain cố định, chạy `setup` với ngrok một lần rồi `start`.
- Server sẵn sàng sau khoảng 6 tới 8 phút kể từ khi Kaggle cấp GPU, nhưng Kaggle đôi khi xếp hàng gần 1 giờ, nên hôm demo cần khởi động sớm.
- Chạy `stop` khi xong để ngừng tính quota 30 giờ GPU mỗi tuần.
- Cloudflare quick tunnel cắt request quá khoảng 100 giây và đổi URL mỗi lần khởi động.
- Kernel trên Kaggle chứa API key nên phải để riêng tư.

**Web app**

```bash
./scripts/run_webapp.sh
```

Mở http://127.0.0.1:8080. Đặt `HOST=0.0.0.0` để mở trong mạng LAN, `RELOAD=1` khi phát triển.

**CLI cho một hợp đồng**

```bash
.venv/bin/python -m E2E.run demo_contracts/VulnerableBank.sol
```

Tham số: `--run-id`, `--detector-threshold`, `--max-fix-attempts 1..2`, `--solidity-root`.

---

## 7. Kiểm thử

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m unittest discover -s tests -t .
```

Bộ test gồm 104 test, trong đó có test hồi quy cho phân tích tĩnh và bước hợp nhất trên 3 hợp đồng SmartBugs-Wild. Kết quả các lần chạy thực nghiệm được lưu trong `data/results/`, mô tả ở `data/README.md`.

---

## 8. Hạn chế

- Macro-F1 0,893 trên toàn tập kiểm tra bị kéo lên bởi dữ liệu tổng hợp, vốn sinh từ ít khuôn mẫu. Con số nên dùng là 0,786 trên dữ liệu thực tế; riêng DAppSCAN chỉ đạt 0,624.
- Detector chỉ phân loại nhị phân, không tự gán loại SWC. Loại SWC đến từ phân tích tĩnh và RAG. Với hàm chỉ detector báo, hệ thống gán loại của ca lỗi giống nhất trong kho tri thức. Cách gán này đúng ở khoảng 51% số hàm như vậy, và Advisor có thể loại kết luận đó.
- Trọng số hợp nhất và ngưỡng `tau_agent` 0,45 trong `phase1_fusion/fusion_calibration.json` được đặt tay, chưa được khớp trên một tập hiệu chuẩn.
- RAG chỉ báo khi hàm giống một ca lỗi đã biết, với cosine từ 0,40. Với dự án không có trong kho như DAppSCAN, kênh này hầu như không lên tiếng.
- Advisor được quyền loại cả phát hiện mà phân tích tĩnh và RAG cùng báo. Chỉ những đoạn mã bảo vệ được LLM trích dẫn nhưng không có thật trong mã mới bị bác.
- Thứ tự các phát hiện Slither trả về không cố định giữa các lần chạy, dù nội dung giống nhau.
- SWC Registry không còn được cập nhật và không phủ lỗi logic nghiệp vụ, oracle hay cross-chain.
- Kết quả sửa lỗi do Claude chấm, chưa thay thế được kiểm tra thủ công. Bản vá do mô hình sinh luôn cần được review và chạy test của dự án trước khi triển khai.

---

## 9. Nguồn dữ liệu

- **DAppSCAN:** [github.com/InPlusLab/DAppSCAN](https://github.com/InPlusLab/DAppSCAN)
- **iAudit / TrustLLM (Solodit):** [sites.google.com/view/trustllm](https://sites.google.com/view/trustllm)
- **SmartBugs-Wild:** [github.com/smartbugs/smartbugs-wild](https://github.com/smartbugs/smartbugs-wild)
- **SWC Registry:** [swcregistry.io](https://swcregistry.io)
- **Bản tổng hợp dùng trong khoá luận:** [huggingface.co/datasets/ntpjr/SmartContractDataset_KLTN2026](https://huggingface.co/datasets/ntpjr/SmartContractDataset_KLTN2026)
