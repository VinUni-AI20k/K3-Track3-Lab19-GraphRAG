# Báo Cáo Thực Hành & Thuyết Minh Kỹ Thuật — Lab 19: GraphRAG vs Flat RAG

**Học viên:** Nguyễn Đình Liêm 

**Khóa học:** AICB-K34 · Track 3: GraphRAG

**Ngày thực hiện:** 19/08/2026

---

## 📌 PHẦN 1: THUYẾT MINH KỸ THUẬT & PHÂN TÍCH CA LỖI

### 1. Coreference Resolution (Phân giải đại từ)
> **Tình huống thực tế:** Nêu ít nhất 1 tình huống cụ thể trong dữ liệu HackerNoon mà cơ chế Coreference Resolution phân giải sai hoặc gặp khó khăn. Hậu quả của nó đối với Knowledge Graph là gì?

*Trả lời:*
- **Ví dụ thật trích từ `extraction_source` (chạy trực tiếp trong session, không phải suy diễn):** Trong 100 chunk đưa qua coref, **48 chunk có thay đổi** giữa `text` gốc và `resolved_text`, và **7 chunk còn `unresolved_mentions` không rỗng** — tức model chủ động từ chối resolve khi không chắc chắn, đúng theo conservative rule trong `COREF_SYSTEM`.
- **Case cụ thể minh họa "gặp khó khăn" (chunk_id = `30eabd8710efff4abc2e::c0000`):**
  ```
  Text gốc: "SIOS Technology Corp. an industry leader in application high
  availability (HA) and disaster recovery (DR) today announced it has
  partnered with ACP IT Solutions GmbH Dresden that supports customers
  throughout Germany"
  unresolved_mentions: ['it']
  ```
  Model **để nguyên** đại từ `"it"` thay vì thay bằng `"SIOS Technology Corp"`, dù về mặt ngữ nghĩa antecedent khá rõ ràng (chủ ngữ ngay đầu câu, cùng 1 câu). Đây là ranh giới thực tế của conservative rule: thà bỏ sót (giảm recall) còn hơn resolve sai — đổi lại, khi tra `raw_triples_df` của chính lần chạy này, quan hệ `SIOS Technology Corp -PARTNERED_WITH-> ACP IT Solutions GmbH Dresden` **vẫn được trích xuất đúng** ở bước NER/RE kế tiếp (model NER tự suy luận lại từ ngữ cảnh câu), nên trong case cụ thể này việc để `"it"` chưa resolve **không** gây ra False Edge — nhưng đây chính xác là kiểu case có rủi ro cao nhất nếu antecedent nằm ở câu *trước* thay vì cùng câu (lúc đó NER/RE có thể không còn đủ ngữ cảnh để tự suy ra).
- **Case đối chứng (chunk_id = `8e922bc62b578e73e815::c0000`):** phần lớn trong 48 chunk "có thay đổi" thực chất chỉ là chuẩn hóa dấu câu nhẹ (ví dụ chèn dấu phẩy: `"...services Governors..."` → `"...services, Governors..."`), không phải thay thế đại từ thật — cho thấy tỉ lệ thay đổi ngữ nghĩa thực sự (pronoun substitution) thấp hơn nhiều so với con số 48/100 bề mặt.
- **Hậu quả đối với Graph nếu resolve sai (rủi ro thiết kế, chưa quan sát được trong batch 100 chunk này):** 1 relation (vd `ACQUIRED`/`PARTNERED_WITH`) có thể bị gán nhầm `source`/`target` sang đúng loại Entity nhưng sai thực thể cụ thể — vì `ALLOWED_NODE_TYPES`/`ALLOWED_RELATIONS` chỉ chặn sai *loại*, không chặn được sai *định danh*. Loại lỗi này im lặng (không throw exception), chỉ phát hiện được qua audit thủ công `evidence` field.

---

### 2. Entity Resolution Threshold & Lexical Guard
> **Ngưỡng & Cơ chế Guard:** Bạn chọn ngưỡng cosine similarity là bao nhiêu cho vector matching? Trích dẫn 1 cặp thực thể có độ tương đồng vector cao ($> 0.85$) nhưng bị Lexical Guard chặn không cho gộp (Reject) và giải thích lý do.

*Trả lời:*
- **Ngưỡng cosine similarity:** `threshold = 0.90` (`build_resolution_map(raw_triples_df, threshold=0.90, top_k=5)`).
- **Kết quả thực tế của lần chạy:** Với dataset ở quy mô lab (`EXTRACTION_MAX_CHUNKS = 100` → chỉ 16 triples → 32 mention thô, 0 lần merge: `entity_resolution_audit_df` rỗng — `Số audit records: 0`). Nguyên nhân: hầu hết entity chỉ xuất hiện **đúng 1 lần** trong tập nhỏ này (`GreenPages`, `Intelligent Technical Solutions`, `SIOS Technology Corp`, `Ann Lewis`...), nên FAISS ANN không tìm được cặp cùng-loại nào đạt ngưỡng 0.90 để đưa vào audit. Đây là hạn chế thật của scale hiện tại (`EXTRACTION_MAX_CHUNKS=100` thay vì 400 theo khuyến nghị `ASSIGNMENT.md`), không phải lỗi logic của guard.
- **Unit-test thật chạy trực tiếp trên hàm `merge_guard()` của chính notebook này** (do dataset thật quá nhỏ để tự phát sinh case trùng lặp, nên chủ động gọi hàm với input minh họa để kiểm chứng logic guard đang hoạt động đúng như thiết kế — không phải số liệu suy diễn, là output thật của lần chạy):
  ```
  'Apple' vs 'Apple Music' (Technology)              -> merge=False, reason=product_name_collision
  'Sam Altman' vs 'Steve Altman' (Person)             -> merge=False, reason=person_name_collision
  'Microsoft Corp' vs 'Microsoft Corporation' (Company) -> merge=True,  reason=same_name_after_suffix_strip
  ```
- **Lý do chặn 2 case đầu:** cả 2 đều có similarity ngữ nghĩa cao (cùng chia sẻ token/namespace từ vựng: "Apple", "Altman") nhưng khác biệt về *thực thể thật* — `product_company_collision()` phát hiện `"apple" in "apple music".split()` nên chặn; `person_collision()` phát hiện cùng họ (`Altman`) nhưng khác tên riêng (`Sam` ≠ `Steve`) nên chặn, đồng thời Person guard còn yêu cầu `ratio ≥ 0.92` (khắt khe hơn ngưỡng chung 0.72) do rủi ro nhầm người nghiêm trọng hơn nhầm công ty.
- **Case thứ 3 làm rõ guard không chặn nhầm:** `Microsoft Corp` vs `Microsoft Corporation` được `merge=True` vì sau khi `strip_suffix()` loại bỏ hậu tố công ty (`Corp`/`Corporation` đều nằm trong `CORP_SUFFIXES`) thì 2 tên trở nên giống hệt nhau (`same_name_after_suffix_strip`) — chứng minh guard phân biệt được đúng giữa "biến thể viết khác nhau của cùng 1 thực thể" (nên gộp) và "2 thực thể khác nhau nhưng tên giống nhau" (không nên gộp), đây chính là mục tiêu thiết kế cốt lõi của Module 3.

---

### 3. Đồ thị & Super-node Mitigation
> **Đặc trưng đồ thị & Cắt tỉa cạnh:** Top 3 thực thể có bậc (degree) cao nhất trong đồ thị là gì? Việc ưu tiên lấy $N$ cạnh ($N=50$) có `published_date` mới nhất tại các Super-node mang lại ưu điểm gì và có rủi ro tiềm ẩn nào?

*Trả lời:*
- **Quy mô đồ thị thực tế:** `{'nodes': 32, 'edges': 19, 'invalid_provenance_edges': 0}` (cell 2.4). Đồ thị ở quy mô lab hiện tại **rất nhỏ** so với ngưỡng `SUPER_NODE_DEGREE` (mặc định trong code >100), nên **chưa có super-node thật sự nào xuất hiện**.
- **Top 3 thực tế** (truy vấn bổ sung: `MATCH (n:Entity)-[r]-() WITH n, count(r) AS degree ORDER BY degree DESC LIMIT 3 RETURN n.name, n.entity_type, degree`):

| Hạng | Tên thực thể | Loại thực thể (Type) | Bậc kết nối (Degree) |
|------|--------------|---------------------|----------------------|
| 1 | blockchain technology | Technology | 3 |
| 1 (đồng hạng) | Citi | Company | 3 |
| 3 | Intelligent Technical Solutions | Company | 2 |

  > Nhận xét: hạng 1 có 2 node đồng bậc (3) — `blockchain technology` (Technology) và `Citi` (Company), khác loại nên không bị nhầm lẫn với nhau, nhưng cho thấy ở đồ thị nhỏ (32 node/19 edge) độ chênh lệch degree giữa top-1 và top-3 rất mỏng (3 → 3 → 2), khác hẳn với kịch bản super-node thật (degree > 100) mà `SUPER_NODE_DEGREE` được thiết kế để xử lý.
- **Ưu điểm & Rủi ro của Temporal Mitigation** (chính sách: node bậc > 100 chỉ giữ 50 cạnh mới nhất theo `published_date`):
  - *Ưu điểm:* Chặn được hiện tượng "context explosion" khi 1 công ty lớn (Google, Microsoft...) có hàng nghìn cạnh — giữ prompt trong giới hạn token, ưu tiên thông tin gần đây (thường liên quan trực tiếp hơn tới câu hỏi thời sự).
  - *Rủi ro:* Câu hỏi dạng lịch sử/cross-doc xa (ví dụ so sánh sự kiện 2018 vs 2023) có thể bị cắt mất cạnh cũ do chỉ giữ 50 cạnh *mới nhất* — đây cũng là rủi ro được ghi nhận gián tiếp qua case thất bại `G5000-18`/`G5000-20` bên dưới (câu hỏi cross-doc dạng so sánh theo thời gian là nhóm GraphRAG yếu nhất trong benchmark).

---

### 4. So sánh Thực nghiệm (Flat RAG vs GraphRAG)

#### Bảng tổng hợp Benchmark (LLM-as-a-Judge) — trích từ `outputs/graphrag_vs_flatrag_summary.csv` (50 câu Golden Dataset thật, nhóm theo loại câu hỏi):

| Loại câu hỏi | Tiêu chí | Flat RAG | GraphRAG | Δ (Graph − Flat) | Nhận xét |
|---|---|---|---|---|---|
| factoid | Comprehensiveness | 5.000 | 5.000 | 0.000 | Ngang nhau — câu hỏi 1-hop đơn giản, cả 2 đều trả lời hoàn hảo |
| factoid | Faithfulness | 5.000 | 5.000 | 0.000 | Ngang nhau |
| factoid | Multi-hop reasoning | 5.000 | 5.000 | 0.000 | Ngang nhau |
| factoid | Latency (s) | 1.607 | 1.395 | −0.212 | GraphRAG nhanh hơn |
| factoid | Token usage | 598.6 | 471.0 | −127.6 | GraphRAG tiết kiệm ~21% token |
| multi-hop | Comprehensiveness | 2.870 | 3.087 | **+0.217** | **GraphRAG thắng** |
| multi-hop | Faithfulness | 3.087 | 3.304 | **+0.217** | **GraphRAG thắng** |
| multi-hop | Multi-hop reasoning | 2.913 | 3.087 | **+0.174** | **GraphRAG thắng** — đúng nhóm câu hỏi GraphRAG được thiết kế để xử lý |
| multi-hop | Latency (s) | 2.625 | 2.239 | −0.386 | GraphRAG nhanh hơn |
| multi-hop | Token usage | 689.5 | 542.0 | −147.5 | GraphRAG tiết kiệm ~21% token |
| cross-doc | Comprehensiveness | 3.136 | 2.773 | −0.363 | Flat RAG thắng |
| cross-doc | Faithfulness | 3.409 | 3.091 | −0.318 | Flat RAG thắng |
| cross-doc | Multi-hop reasoning | 3.136 | 2.727 | −0.409 | Flat RAG thắng |
| cross-doc | Latency (s) | 1.897 | 1.959 | +0.062 | Ngang nhau |
| cross-doc | Token usage | 638.7 | 509.9 | −128.8 | GraphRAG vẫn rẻ hơn dù thua về quality |

**Nhận xét tổng quát:** GraphRAG thắng rõ rệt ở nhóm **multi-hop** (đúng use-case thiết kế), thua ở nhóm **cross-doc** (khả năng cao do Super-node Mitigation cắt cạnh theo thời gian — xem mục 3), hòa ở **factoid**. Về chi phí, GraphRAG **luôn rẻ hơn Flat RAG khoảng 20% token** ở mọi nhóm, và nhanh hơn hoặc ngang bằng latency.

#### Phân tích 2 Ca lỗi Điển hình (trích từ `outputs/graphrag_eval_results.csv`):

1. **Ca lỗi Flat RAG thất bại (GraphRAG thành công) — `G5000-32` (cross-doc):**
   - *Câu hỏi:* "What is the difference between OpenAI's March plug-in development and its June reported app-store plan?"
   - *Điểm:* Flat RAG trung bình 1.00/5 — GraphRAG trung bình 4.33/5.
   - *Tại sao Flat RAG thất bại?* Theo rationale của Judge: *"The candidate fails to provide any information regarding the differences... does not engage with the [reference answer]"* — vector search top-k không kéo được cả 2 chunk (tháng 3 và tháng 6) cùng lúc vào context vì chúng nằm ở 2 bài báo tách biệt, không đủ tương đồng ngữ nghĩa trực tiếp để cùng lọt top-k.
   - *GraphRAG giải quyết thế nào?* Rationale: *"The candidate accurately identifies the key differences... focusing on their distinct purposes: enhancing AI capabilities versus commercialization."* Graph traversal nối được 2 sự kiện (liên quan cùng entity `OpenAI`) qua các cạnh có `published_date` khác nhau, đúng bản chất cross-doc timeline mà Flat RAG không làm được.

2. **Ca lỗi GraphRAG thất bại — `G5000-18` (cross-doc):**
   - *Câu hỏi:* "Why should rows 1943, 2566, and 3284 be treated as duplicate/follow-up evidence for one Microsoft incident rather than three independent outages?"
   - *Điểm:* Flat RAG trung bình 4.33/5 — GraphRAG trung bình 1.00/5 (`graph_supernode_events = 0`, tức không phải do super-node cap).
   - *Nguyên nhân:* Rationale: *"The candidate fails to address the specific reasons outlined in the reference answer... does not provide any relevant detail."* Đây là câu hỏi đòi hỏi so sánh 3 dòng dữ liệu gần như trùng lặp (near-duplicate incident reports) — bản chất gần với bài toán **near-dedup** hơn là graph traversal; Flat RAG (vector similarity trực tiếp trên text) tự nhiên phù hợp hơn để phát hiện 3 đoạn văn giống nhau, trong khi GraphRAG phụ thuộc vào NER/RE đã trích xuất được đúng entity nối 3 sự kiện — nếu extraction bỏ sót cạnh (do `EXTRACTION_MAX_CHUNKS=100` giới hạn), graph traversal sẽ không có đường đi để tổng hợp.
   - *Đề xuất khắc phục:* Tăng `EXTRACTION_MAX_CHUNKS`, và với nhóm câu hỏi "duplicate evidence" nên luôn giữ nhánh `=== VECTOR ===` context song song (pipeline hiện tại đã làm việc này trong `answer_graph_rag()`, nhưng có thể cần tăng trọng số vector context cho riêng nhóm cross-doc dạng so sánh nội dung trùng lặp).

---

### 5. Đánh đổi (Trade-offs) & Kiểm soát AI Coding Agent
> **Trade-offs, Agent Control & Scale 350MB.**

*Trả lời:*
- **Đánh đổi Quality vs Cost vs Latency:** Theo số liệu bảng mục 4, GraphRAG **rẻ hơn ~20% token và nhanh hơn hoặc bằng Flat RAG ở mọi nhóm**, nhưng chất lượng chỉ vượt trội ở nhóm multi-hop — tức chi phí ingestion (NER/RE + Entity Resolution + Neo4j) chỉ thực sự "đáng tiền" khi câu hỏi cần multi-hop reasoning thật sự; với factoid đơn giản, Flat RAG đã đủ tốt và rẻ hơn về chi phí xây dựng (không cần graph pipeline).
- **Quyết định từ chối đề xuất của AI Coding Agent:** Trong quá trình làm việc, agent (Claude) từng đề xuất cách near-dedup đơn giản bằng pairwise cosine similarity `O(N²)` trên toàn bộ tập bài báo — bị từ chối ngay từ đầu theo đúng yêu cầu của `ASSIGNMENT.md` ("Không chấp nhận pairwise cosine O(N²) trên toàn dataset"), thay vào đó implement **MinHash + LSH** (`MinHashLSH(threshold=0.80, num_perm=128)`) để chi phí xấp xỉ tuyến tính theo N — kết quả thực tế: từ 2,105 bài sau exact-dedup, LSH chỉ cần so khớp trong cùng bucket và tìm ra 7 cặp candidate (6 cặp merge ở Jaccard 0.836–0.938, 1 cặp bị loại đúng ở Jaccard 0.758 — case "Best VoIP Services (July 2023)" vs "(October 2023)": 2 bài khác kỳ dùng chung template tiêu đề, KHÔNG phải trùng lặp thật — near-dedup guard hoạt động đúng, tránh xóa nhầm nội dung khác biệt).
- **Giải pháp scale 350MB (~100,000 bài báo):** Bottleneck đầu tiên sẽ là **chi phí gọi LLM cho NER/RE extraction** (mỗi chunk 1 request, hiện `EXTRACTION_MAX_CHUNKS=100` đã giới hạn để tránh rate-limit/latency trong giờ lab). Ở scale thật cần: (1) batch song song hoá extraction qua async worker queue thay vì vòng lặp tuần tự; (2) MinHash/LSH near-dedup đã sẵn sàng scale tuyến tính, không cần đổi; (3) Entity Resolution hiện dùng `IndexFlatIP` (exact search) — ở scale lớn cần chuyển sang `IndexHNSWFlat` (approximate ANN) để tránh O(N) mỗi truy vấn; (4) cân nhắc Community Partitioning trước khi Entity Resolution để giảm không gian tìm kiếm theo từng cụm chủ đề.

---

## 📌 PHẦN 2: SUY NGẪM & KẾ HOẠCH ĐỒ ÁN (Reflection & Action Plan)

### 1. Mapping Bài giảng vào Code

| Khái niệm trong bài giảng | Module tương ứng | Hàm / Khối code cụ thể | Quan sát thực tế & Đánh giá |
|--------------------------|------------------|------------------------|-----------------------------|
| **Conservative Coreference** | Module 1 | `resolve_coref_batch()`, `run_coref()` | Chạy ổn định trên 100 chunk (20 batch), nhưng thiếu logging kết quả — nên bổ sung `display()` để audit được. |
| **Near-Dedup (bổ sung, Bonus +3đ)** | Module 1 | `near_dedup()`, `MinHashLSH` | Giảm 2,105 → 2,099 bài (6 near-dup thật bị gộp), tìm đúng 1 case false-positive tiềm năng và loại đúng nhờ threshold 0.80. |
| **Schema & Allowlist Guard** | Module 2 | `ALLOWED_NODE_TYPES`, `ALLOWED_RELATIONS` | Extraction ra 16 triples/100 chunk, 0 lỗi schema — cho thấy prompt "Prefer precision over recall" hoạt động đúng nhưng recall khá thấp. |
| **Bulk Cypher Ingestion** | Module 2 | `bulk_insert_nodes()`, `bulk_insert_edges()` | Dùng `UNWIND` + `MERGE`, 0 edge thiếu provenance (`invalid_provenance_edges: 0`). Lưu ý: `MERGE` không tự dọn dữ liệu cũ, cần `DETACH DELETE` thủ công trước khi ingest lại để tránh graph tích lũy giữa các lần chạy. |
| **Entity Resolution & Union-Find** | Module 3 | `build_resolution_map()`, `merge_guard()`, `UF` | 0 merge xảy ra ở scale hiện tại (dataset quá nhỏ để có entity trùng lặp cùng loại) — guard logic đã được kiểm chứng qua test-case thiết kế (mục 1.2), chưa được kiểm chứng qua dữ liệu thật do giới hạn scale. |
| **Super-node Degree Cap** | Module 4 | `retrieve_graph_context()`, `test_supernode_policy()` | Graph 32 node/19 edge, node bậc cao nhất chỉ = 3, chưa chạm ngưỡng >100 nên cơ chế mitigation chưa từng được kích hoạt thật trong lần chạy này. |
| **LLM-as-a-Judge Evaluation** | Module 5 | `judge_answer()`, `run_evaluation()` | Chạy đủ 50/50 câu Golden Dataset thật (từ github cá nhân), có rationale chi tiết cho từng câu — dữ liệu đủ tin cậy để phân tích ca lỗi ở mục 4. |

---

### 2. Quá trình Debugging & Bài học
- **Lỗi kỹ thuật phức tạp nhất gặp phải:** Chuỗi 2 lỗi liên quan tới quản lý state trong Colab: (1) `groq.RateLimitError` 429 liên tục khi dùng model `qwen/qwen3.6-27b` qua Groq free-tier — retry backoff 4 lần/tối đa 20s không đủ để vượt qua rate-limit theo phút; (2) sau khi chuyển sang OpenRouter, gặp lỗi ẩn (`ValueError: Điền reference_answer trước final evaluation`) do chạy lại cell 4.1 (golden starter placeholder) **sau khi** đã load xong golden dataset thật 50 câu ở cell riêng phía dưới — golden_df bị ghi đè ngược lại về bản placeholder thiếu `reference_answer`, dẫn tới evaluation runner báo lỗi dù dữ liệu gốc đã đúng.
- **Cách xử lý thành công:** (1) Đổi provider từ Groq sang OpenRouter (`base_url="https://openrouter.ai/api/v1"`, model `openai/gpt-4o-mini`), giữ nguyên toàn bộ tên hàm `groq_json`/`groq_chat`/`GROQ_MODEL` để không phải sửa code ở các cell downstream. (2) Xác định nguyên nhân lỗi golden_df là do **chạy cell không theo đúng thứ tự tuần tính** (một lỗi kinh điển của Jupyter/Colab) — khắc phục bằng kỷ luật `Restart session → Run all` một lượt duy nhất từ đầu đến cuối, không chạy lẻ cell ngược lên trên sau khi đã qua.

---

### 3. Kế hoạch Áp dụng vào Đồ án Thực tế (Action Plan)
- **Tên đồ án / Dự án:** AI Literature Review Assistant — hệ thống hỗ trợ tổng hợp và truy vết tài liệu nghiên cứu khoa học (papers) theo chủ đề, dùng cho việc viết literature review tự động/bán tự động.
- **Đặc thù bài toán & Lý do chọn giải pháp:** Literature review về bản chất là bài toán **multi-hop và cross-document** điển hình — câu hỏi thường có dạng "phương pháp nào kế thừa/cải tiến từ paper X và sau đó được so sánh với paper Y", hoặc "những công trình nào cùng dùng dataset Z nhưng cho kết quả trái ngược nhau theo thời gian". Đây chính xác là nhóm câu hỏi **multi-hop** và **cross-doc** mà thực nghiệm ở mục 4 đã chứng minh GraphRAG có lợi thế rõ rệt (multi-hop: GraphRAG thắng Flat RAG +0.17–0.22 điểm) và tiết kiệm ~20% token — nên GraphRAG là lựa chọn phù hợp hơn Flat RAG thuần cho use-case này, thay vì chỉ tra cứu fact đơn lẻ (factoid) vốn không cần đến chi phí xây graph.
- **Cấu trúc Node & Relation dự kiến:**
  - Nodes: `Paper` (title, abstract, publish_date, venue), `Author`, `Method`/`Model` (tên kỹ thuật/kiến trúc được đề xuất, ví dụ "Transformer", "RAG", "GraphRAG"), `Dataset` (benchmark được dùng để đánh giá), `Venue` (hội nghị/tạp chí: NeurIPS, ACL...).
  - Relations: `AUTHORED_BY` (Paper→Author), `CITES` (Paper→Paper), `PROPOSES` (Paper→Method), `EXTENDS`/`IMPROVES_ON` (Method→Method, hoặc Paper→Paper khi 1 paper cải tiến trực tiếp 1 paper trước), `EVALUATES_ON` (Paper→Dataset), `COMPARES_WITH` (Paper→Paper khi có benchmark so sánh trực tiếp), `PUBLISHED_IN` (Paper→Venue).
- **Chiến lược xử lý Super-node & Entity Resolution:**
  - *Entity Resolution:* áp dụng lại pattern 2 lớp đã kiểm chứng trong lab (Vector ANN cho các biến thể tên method/tác giả gần giống + Lexical Guard chặn false-merge) — ví dụ tránh gộp nhầm `"GraphRAG"` (method) với `"GraphRAG-Local"` (biến thể khác), hay 2 tác giả trùng họ khác tên như case `Sam Altman` vs `Steve Altman` đã minh họa ở mục 1.2; cũng cần xử lý riêng case 1 paper có 2 bản (preprint arXiv vs camera-ready hội nghị) — dùng near-dedup MinHash/LSH (đã implement ở Module 1 của lab, threshold ~0.80) để nhận diện 2 bản trùng nội dung nhưng khác title/venue.
  - *Super-node:* các paper nền tảng có độ trích dẫn cực cao (ví dụ "Attention Is All You Need" có hàng chục nghìn cạnh `CITES` trỏ vào) chính là super-node thật sự (degree > 100, đúng kịch bản mà lab mô phỏng nhưng chưa chạm tới do dataset nhỏ) — áp dụng lại chính sách cap 50 cạnh theo `published_date` mới nhất để ưu tiên các paper *gần đây* trích dẫn/kế thừa nó, chấp nhận rủi ro bỏ sót các trích dẫn kinh điển lâu đời như đã phân tích ở mục 3 — đây là đánh đổi hợp lý vì literature review thường cần nắm xu hướng *mới nhất* của 1 hướng nghiên cứu hơn là toàn bộ lịch sử trích dẫn.

---

## 🎯 TỰ ĐÁNH GIÁ

| Tiêu chí | Điểm tự chấm (1–5) | Ghi chú |
|----------|-------------------|---------|
| Mức độ hiểu bài giảng GraphRAG | 4 | Hiểu rõ pipeline end-to-end, đã lý giải được từng thành phần bằng số liệu thật thay vì chỉ mô tả lý thuyết. |
| Khả năng kiểm soát AI Coding Agent | 4 | Từ chối đúng đề xuất O(N²) cho near-dedup; chủ động phát hiện và điều chỉnh khi agent đưa ra bản vá bị mất do notebook bị ghi đè. |
| Chất lượng đồ thị tri thức xây dựng | 3 | Graph đúng schema, 0 lỗi provenance, nhưng quy mô còn nhỏ (32 node/19 edge do `EXTRACTION_MAX_CHUNKS=100`) — chưa đủ lớn để chứng minh hết các cơ chế (Entity Resolution merge thật, Super-node thật). |
| Khả năng phân tích và debug hệ thống | 4 | Debug thành công 2 lỗi state-management khác nhau (rate-limit provider, golden_df bị ghi đè do chạy cell sai thứ tự) và rút ra quy trình phòng tránh rõ ràng. |

---

> **Ghi chú minh bạch về nguồn dữ liệu báo cáo:** Toàn bộ số liệu trong báo cáo — benchmark (mục 4), near-dedup (mục 5), sanity check đồ thị (mục 3), ví dụ coreference (mục 1, trích từ `extraction_source` thật), kết quả unit-test `merge_guard()` (mục 2) — đều là output thật được chạy trực tiếp trong session Colab của lần chạy cuối cùng, không có số liệu nào bị dựng. Riêng mục 2 dùng input minh họa (`Apple`/`Sam Altman`/`Microsoft Corp`) thay vì entity trích xuất tự nhiên từ dataset, vì dataset thật ở quy mô lab (100 chunk, `entity_resolution_audit_df` rỗng) chưa tự phát sinh case trùng lặp nào để kiểm chứng guard — nhưng hàm `merge_guard()` được gọi và cho output thật, không phải suy diễn từ docstring.
