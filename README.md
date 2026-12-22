# Entity-Centric-Aspect-Based-Sentiment-Analysis-at-Scale-cho-Game-Show
Hệ thống phân tích cảm xúc theo thực thể và khía cạnh trên luồng bình luận Game Show
## Thành viên: 
1.Trịnh Quang Anh - 24520132
2.Nguyễn Quốc Triệu - 24521855
## Kiến trúc:
             DATA COLLECTION
                    │
          YouTube Game Show
                    │
              Comment Crawler
                    │
                    ▼
             ┌─────────────┐
             │    Kafka    │
             │ raw-comment │
             └──────┬──────┘
                    │
                    ▼
        ┌───────────────────────┐
        │ Spark Structured      │
        │ Streaming             │
        │                       │
        │ Cleaning              │
        │ Deduplication         │
        │ Normalization         │
        │ Windowing             │
        └───────────┬───────────┘
                    │
                    ▼
              ABSA AI SERVICE
                    │
        ┌───────────┼───────────┐
        ▼           ▼           ▼
      Entity      Aspect     Opinion Span
    Extraction   Detection    Extraction
        │           │           │
        └───────────┼───────────┘
                    ▼
               Sentiment
              Classification
                    │
                    ▼
              Enriched Kafka
                    │
          ┌─────────┴──────────┐
          ▼                    ▼
    Elasticsearch          PostgreSQL
          │                    │
          └─────────┬──────────┘
                    ▼
                FastAPI
                    │
                    ▼
              Web Dashboard
## Technology Stack:
**Big Data:**
-Apache Kafka – streaming message broker
-Apache Spark Structured Streaming – real-time stream processing
**Artificial Intelligence / NLP:**
-Python
-PyTorch
-Hugging Face Transformers
-PhoBERT / XLM-R
-Vietnamese NLP preprocessing
**Backend:**
-FastAPI
-PostgreSQL
-Elasticsearch
**Frontend:**
-React
-Recharts / Chart.js
**Deployment:**
-Docker

# Entity-Centric Aspect-Based Sentiment Analysis at Scale cho Game Show

Hệ thống thu thập bình luận YouTube, phân tích cảm xúc theo thực thể và khía cạnh bằng PhoBERT, rồi hiển thị kết quả trên dashboard.

## Luồng xử lý

```mermaid
flowchart LR
    A[YouTube Crawler] -->|raw-comment| B[Spark Structured Streaming]
    B <-->|/predict| C[PhoBERT AI Service :8001]
    B -->|enriched-comment| D[Storage Consumer]
    D --> E[(PostgreSQL :5435)]
    D --> F[(Elasticsearch :9200)]
    E & F --> G[Dashboard Backend :8002]
    G --> H[React Dashboard]
```

# Hướng dẫn cài đặt và chạy hệ thống

## 1. Yêu cầu môi trường

- Python và môi trường ảo (venv)
- Docker Desktop và Docker Compose
- Node.js và npm
- Java (tương thích với phiên bản Spark)
- YouTube Data API Key
- Windows PowerShell

## 2. Kích hoạt môi trường ảo

Di chuyển đến thư mục gốc của dự án:

```powershell
cd D:\Entity-Centric-Aspect-Based-Sentiment-Analysis-at-Scale-cho-Game-Show
```

Kích hoạt môi trường ảo:

```powershell
.\.venv\Scripts\Activate.ps1
```

**Lưu ý:** Mỗi service cần được chạy trong một terminal riêng.
Đối với các service Python, cần kích hoạt môi trường ảo
và đứng tại thư mục gốc của dự án.

## 3. Khởi động Docker

Khởi động các dịch vụ Kafka, PostgreSQL và Elasticsearch:

```powershell
cd kafka
docker compose up -d
cd ..
```

Kiểm tra trạng thái container:

```powershell
docker ps
```

Các cổng được sử dụng:

| Service | Địa chỉ |
|---|---|
| Kafka | localhost:19092 |
| PostgreSQL | localhost:5435 |
| Elasticsearch | localhost:9200 |
| PhoBERT AI Service | localhost:8001 |
| Dashboard Backend | localhost:8002 |
| React Dashboard | localhost:5173 |

## 4. Khởi động PhoBERT AI Service

Mở terminal mới và chạy:

```powershell
python -X utf8 -m uvicorn serving.app:app --host 127.0.0.1 --port 8001
```

Truy cập Swagger UI để kiểm tra API:

- http://127.0.0.1:8001/docs

AI Service chịu trách nhiệm nhận diện thực thể, trích xuất
khía cạnh, phân tích cảm xúc và xác định quan hệ giữa
thực thể với ý kiến.

## 5. Khởi động Storage Consumer

Mở terminal mới và chạy:

```powershell
python -X utf8 database\storage_consumer.py `
  --pg-host 127.0.0.1 `
  --pg-port 5435 `
  --bootstrap-servers 127.0.0.1:19092 `
  --topic enriched-comment `
  --es-url http://127.0.0.1:9200 `
  --log-file logs\storage_consumer.log
```

Storage Consumer thực hiện:

- Đọc kết quả phân tích từ Kafka topic `enriched-comment`.
- Lưu dữ liệu vào PostgreSQL.
- Đồng bộ dữ liệu sang Elasticsearch.
- Ghi nhật ký xử lý vào thư mục `logs`.

Đảm bảo thông tin kết nối PostgreSQL đã được cấu hình
đúng trước khi chạy.

## 6. Khởi động YouTube Crawler

Mở terminal mới và chạy:

```powershell
python -X utf8 crawler\youtube_stream_crawler.py `
  --video-id cwlToxaWuL8 `
  --video-id w-Ele0UMXr0 `
  --video-id v9L5EUtYuG8 `
  --backfill 170 `
  --interval 60 `
  --bootstrap-servers 127.0.0.1:19092 `
  --state-file state\youtube_500_test.json `
  --log-file logs\youtube_500_test.log
```

YouTube Crawler thực hiện:

- Thu thập bình luận từ 3 video YouTube.
- Backfill tối đa 170 bình luận cho mỗi video.
- Tổng số bình luận backfill dự kiến tối đa là 510.
- Kiểm tra bình luận mới mỗi 60 giây.
- Đẩy dữ liệu vào Kafka topic `raw-comment`.
- Lưu trạng thái thu thập để hạn chế trùng lặp dữ liệu.

## 7. Khởi động Spark Structured Streaming

Mở terminal mới và chạy:

```powershell
python -X utf8 streaming\spark_streaming_absa.py `
  --bootstrap-servers 127.0.0.1:19092 `
  --raw-topic raw-comment `
  --enriched-topic enriched-comment `
  --starting-offsets earliest `
  --ai-url http://127.0.0.1:8001/predict `
  --checkpoint-dir .\state\spark_checkpoints\youtube_510_test `
  --preprocessed-output .\data\cleaned\youtube_510_test.jsonl `
  --available-now `
  --log-file logs\spark_youtube_510.log
```

Spark Structured Streaming thực hiện:

- Đọc bình luận từ Kafka topic `raw-comment`.
- Tiền xử lý và làm sạch dữ liệu.
- Gửi bình luận đến PhoBERT AI Service.
- Nhận kết quả phân tích ABSA.
- Đẩy kết quả vào Kafka topic `enriched-comment`.
- Lưu dữ liệu tiền xử lý và checkpoint.

### Chế độ xử lý dữ liệu

- Có `--available-now`: xử lý dữ liệu hiện có rồi tự động dừng.
- Không có `--available-now`: chạy streaming liên tục.

Để chạy hệ thống theo thời gian thực, loại bỏ tham số
`--available-now` khỏi câu lệnh trên.

## 8. Khởi động Dashboard Backend

Mở terminal mới tại thư mục gốc của dự án:

```powershell
python -X utf8 -m uvicorn dashboard.backend.main:app --host 127.0.0.1 --port 8002 --reload
```

Truy cập Swagger UI:

- http://127.0.0.1:8002/docs

Kiểm tra API tổng quan:

```powershell
Invoke-RestMethod http://127.0.0.1:8002/api/dashboard/overview
```

Dashboard Backend cung cấp API truy xuất dữ liệu phân tích
để phục vụ thống kê và trực quan hóa trên giao diện.

## 9. Khởi động React Dashboard

Mở terminal mới:

```powershell
cd D:\Entity-Centric-Aspect-Based-Sentiment-Analysis-at-Scale-cho-Game-Show\dashboard\frontend
```

Cài đặt dependencies:

```powershell
npm install
```

Khởi động frontend:

```powershell
npm run dev
```

Truy cập Dashboard:

- http://localhost:5173

Lệnh `npm install` chỉ cần chạy trong lần đầu hoặc khi
dependencies của dự án thay đổi.

## 10. Luồng xử lý dữ liệu

```mermaid
flowchart TD
    A[YouTube Comments] --> B[YouTube Crawler]
    B --> C[Kafka: raw-comment]
    C --> D[Spark Structured Streaming]
    D --> E[PhoBERT AI Service]
    E --> D
    D --> F[Kafka: enriched-comment]
    F --> G[Storage Consumer]
    G --> H[PostgreSQL]
    G --> I[Elasticsearch]
    H --> J[Dashboard Backend]
    I --> J
    J --> K[React Dashboard]
```

## 11. Reset dữ liệu hệ thống

> [!WARNING]
> Các thao tác bên dưới sẽ xóa dữ liệu bình luận,
> kết quả phân tích, Kafka topics và checkpoint tương ứng.
> Chỉ thực hiện khi cần kiểm thử lại từ đầu.

Trước khi reset, dừng các tiến trình sau bằng `Ctrl + C`:

- YouTube Crawler.
- Spark Structured Streaming.
- Storage Consumer.

Giữ các Docker container tiếp tục hoạt động.

### 11.1. Reset PostgreSQL

```powershell
docker exec absa-postgres psql -U absa -d absa_gameshow -c "TRUNCATE TABLE absa_aspects, enriched_comments RESTART IDENTITY;"
```

### 11.2. Reset Elasticsearch

```powershell
Invoke-RestMethod `
  -Method POST `
  -Uri "http://127.0.0.1:9200/absa-enriched-comments/_delete_by_query?refresh=true" `
  -ContentType "application/json" `
  -Body '{"query":{"match_all":{}}}'
```

### 11.3. Reset Kafka Consumer Group

```powershell
docker exec absa-kafka kafka-consumer-groups --bootstrap-server kafka:29092 --delete --group absa-result-group
```

Consumer Group phải không còn consumer hoạt động
trước khi thực hiện lệnh xóa.

### 11.4. Xóa Kafka Topics

```powershell
docker exec absa-kafka kafka-topics --bootstrap-server kafka:29092 --delete --topic raw-comment

docker exec absa-kafka kafka-topics --bootstrap-server kafka:29092 --delete --topic enriched-comment
```

Kiểm tra danh sách topic:

```powershell
docker exec absa-kafka kafka-topics --bootstrap-server kafka:29092 --list
```

Chờ các topic cũ được xóa hoàn toàn trước khi tạo lại.

### 11.5. Tạo lại Kafka Topics

```powershell
docker exec absa-kafka kafka-topics --bootstrap-server kafka:29092 --create --if-not-exists --topic raw-comment --partitions 1 --replication-factor 1

docker exec absa-kafka kafka-topics --bootstrap-server kafka:29092 --create --if-not-exists --topic enriched-comment --partitions 1 --replication-factor 1
```

### 11.6. Xóa Crawler State và Spark Checkpoint

Thực hiện tại thư mục gốc của dự án:

```powershell
Remove-Item .\state\youtube_500_test.json -Force -ErrorAction SilentlyContinue

Remove-Item .\state\spark_checkpoints\youtube_510_test -Recurse -Force -ErrorAction SilentlyContinue

Remove-Item .\data\cleaned\youtube_510_test.jsonl -Force -ErrorAction SilentlyContinue
```

Nếu đã sử dụng cấu hình `dashboard_live` trước đó,
có thể xóa thêm các file tương ứng:

```powershell
Remove-Item .\state\dashboard_crawler_state.json -Force -ErrorAction SilentlyContinue

Remove-Item .\state\spark_checkpoints\dashboard_live -Recurse -Force -ErrorAction SilentlyContinue

Remove-Item .\data\cleaned\dashboard_live.jsonl -Force -ErrorAction SilentlyContinue
```

Sau khi reset hoàn tất, khởi động lại Storage Consumer,
YouTube Crawler và Spark Structured Streaming.

## 12. Kiểm tra hệ thống

### Kiểm tra Docker

```powershell
docker ps
```

### Kiểm tra Kafka Topics

```powershell
docker exec absa-kafka kafka-topics --bootstrap-server kafka:29092 --list
```

### Kiểm tra số lượng bình luận trong PostgreSQL

```powershell
docker exec absa-postgres psql -U absa -d absa_gameshow -c "SELECT COUNT(*) FROM enriched_comments;"
```

### Kiểm tra số lượng kết quả ABSA

```powershell
docker exec absa-postgres psql -U absa -d absa_gameshow -c "SELECT COUNT(*) FROM absa_aspects;"
```

### Kiểm tra Elasticsearch

```powershell
Invoke-RestMethod http://127.0.0.1:9200/absa-enriched-comments/_count
```

### Kiểm tra Dashboard API

```powershell
Invoke-RestMethod http://127.0.0.1:8002/api/dashboard/overview
```

## 13. Dừng hệ thống

Dừng các tiến trình Python và React bằng `Ctrl + C`
tại từng terminal tương ứng.

Dừng Docker để giải phóng tài nguyên:

```powershell
cd kafka
docker compose stop
cd ..
```

Khởi động lại Docker khi cần sử dụng:

```powershell
cd kafka
docker compose up -d
cd ..
```

Không sử dụng `docker compose down -v` nếu muốn giữ lại
dữ liệu được lưu trong Docker volumes.

Set-ExecutionPolicy -Scope Process Bypass
  .\reset_pipeline.ps1