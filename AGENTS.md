# Hướng dẫn agent — MMCultureQA

## Phạm vi dự án

- `Multimodal_Cultural_Question_Answering/` là repo chính để phát triển, tái lập thí nghiệm và chuẩn bị bài nộp SemEval 2027 MMCultureQA. Phạm vi hiện tại là Task 2, câu hỏi văn bản + ảnh → câu trả lời tiếng Anh, với cấu hình MENA `qa_mena_en`.
- Đọc `README.md` để biết lộ trình và kiến trúc dự kiến. Ưu tiên hoàn thành benchmark zero-shot trước khi mở rộng sang tối ưu prompt, RAG, fine-tuning hoặc ensemble, trừ khi task yêu cầu khác.
- `../mmcultureqa/` là checkout tham chiếu của repo ban tổ chức và có thể chứa chỉnh sửa local. Đọc diff trước khi tái sử dụng. Khi cần xác nhận quy định hoặc kết quả, dùng phiên bản đã xác minh của [repo ban tổ chức](https://github.com/mmcultureqa-semeval27/mmcultureqa) và [hướng dẫn tham gia](https://mmcultureqa-semeval27.github.io/participate/). Ghi commit của checker và scorer đã dùng.

## Kiến trúc đích

Tạo thành phần khi task cần và kiểm tra file thực tế trước khi dùng đường dẫn trong lộ trình README.

| Thư mục | Trách nhiệm |
| --- | --- |
| `configs/` | Cấu hình chạy có thể tái lập, gồm dataset, model, quantization và tham số inference. |
| `notebooks/` | Điểm chạy Colab theo GPU, gồm thiết lập runtime, đọc config và gọi pipeline chung. |
| `src/` | Logic dùng chung cho đọc dữ liệu, tải model, prompt, inference và đánh giá. |
| `data/` | Dữ liệu dùng khi chạy. Giữ media, dataset tải về, checkpoint và thông tin xác thực ngoài Git. |
| `results/` | Kết quả benchmark, dự đoán và hình dùng cho báo cáo. Ghi nguồn bằng chứng cho từng dòng điểm. |

## Nhận việc và bàn giao

1. Bắt đầu tại root của repo chính. Kiểm tra `git status --short --branch`, `git remote -v` và các file liên quan. Giữ thay đổi đang có của người khác.
2. Ghi trên task hoặc PR mục tiêu, file dự kiến sửa và tiêu chí hoàn thành. Khi có nhiều agent, xác định người phụ trách cho từng phần và tránh để hai agent sửa cùng một file đồng thời.
3. Dùng skill theo việc nếu môi trường có hỗ trợ. Dùng `ponytail` khi triển khai hoặc review code, `data-analytics:jupyter-notebooks` khi sửa notebook, và `data-analytics:analyze-data-quality` khi điều tra ID, split, dữ liệu hoặc metric. Khi triển khai code, dùng Antigravity CLI (`agy`) theo cấu hình khả dụng, rồi tự review diff và chạy kiểm tra. Báo rõ nếu CLI, tài khoản hoặc model gặp giới hạn.
4. Bàn giao bằng danh sách file đã đổi, lệnh kiểm tra và kết quả, đường dẫn bằng chứng, phần còn mở và bước tiếp theo. Dùng commit nhỏ với thông điệp tiếng Anh cho từng phần đã kiểm chứng. Chỉ push hoặc nộp ra ngoài khi người dùng đã giao việc đó.

## Thí nghiệm và bài nộp

- Với benchmark zero-shot, giữ giao thức so sánh trong README. Ghi dataset revision, split và track, model ID và revision, GPU, quantization, prompt, tham số sinh đáp án, seed, commit code, số mẫu và đường dẫn dự đoán. Ghi riêng khi cấu hình hoặc split thay đổi.
- Sau khi sửa pipeline, chạy thử một tập nhỏ có ID thật, ảnh thật và câu hỏi thật trước khi chạy toàn split. Báo rõ kết quả từ dữ liệu giả lập, chạy thử, chạy đủ split hay leaderboard. Chỉ điền điểm vào bảng kết quả khi có log scorer hoặc kết quả từ leaderboard để đối chiếu.
- Khi chấm local, dùng split có đáp án chuẩn và cấu hình scorer chính thức cho BERTScore F1. Giữ nhãn đánh giá ngoài dữ liệu dùng để tinh chỉnh. Ghi metric, phiên bản scorer và số câu có đáp án.
- Xuất một mảng JSON, mỗi ID có một object gồm `id`, `answer` và `lang`. Dùng `lang: "en"` cho track hiện tại. Đối chiếu đúng track, phase và split theo hướng dẫn hiện hành. Dùng checker chính thức với `--ids` trên file thực tế sẽ nộp, kể cả khi đóng ZIP. Kiểm tra và ghi lại số ID khớp, số câu trả lời rỗng và đường dẫn artifact.

Ví dụ khi checkout checker đã được xác minh nằm ở `../mmcultureqa/`. Thay hai đường dẫn dữ liệu bằng file của lần chạy thực tế.

```sh
python ../mmcultureqa/format_checker/check_format.py --pred "path/to/submission.zip" --lang en --ids "path/to/qa_mena_devtest_en.parquet"
```
