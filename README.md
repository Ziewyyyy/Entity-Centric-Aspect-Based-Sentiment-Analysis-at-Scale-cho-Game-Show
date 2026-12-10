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

## Yêu cầu

- Windows với PowerShell
- Python và môi trường ảo `.venv` đã cài đủ thư viện
- Docker Desktop
- Java (cho Spark)
- Node.js và npm

## Hướng dẫn chạy

Mỗi dịch vụ chạy trong **một cửa sổ PowerShell riêng**. Với các lệnh Python và Docker, trước tiên vào thư mục dự án và kích hoạt môi trường ảo:

```powershell
cd D:\Entity-Centric-Aspect-Based-Sentiment-Analysis-at-Scale-cho-Game-Show
.\.venv\Scripts\Activate.ps1
```

### 1. Khởi động Kafka, PostgreSQL, Elasticsearch

```powershell
docker compose up -d
```

### 2. Chạy PhoBERT AI Service

```powershell
python -X utf8 -m uvicorn serving.app:app --host 127.0.0.1 --port 8001
```

Kiểm tra: <http://127.0.0.1:8001/docs>

### 3. Chạy Storage Consumer

```powershell
python -X utf8 database\storage_consumer.py `
  --pg-host 127.0.0.1 `
  --pg-port 5435 `
  --bootstrap-servers 127.0.0.1:19092 `
  --topic enriched-comment `
  --es-url http://127.0.0.1:9200 `
  --log-file logs\storage_consumer.log
```

### 4. Chạy YouTube Crawler (lấy bình luận thật)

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

### 5. Chạy Spark Structured Streaming

Chạy sau khi crawler đã đẩy bình luận vào Kafka. Do có `--available-now`, Spark xử lý dữ liệu đang có rồi dừng; chạy lại lệnh để xử lý bình luận mới.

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

### 6. Chạy Dashboard Backend

```powershell
python -X utf8 -m uvicorn dashboard.backend.main:app --host 127.0.0.1 --port 8002 --reload
```

Kiểm tra tại <http://127.0.0.1:8002/docs> hoặc bằng lệnh:

```powershell
Invoke-RestMethod http://127.0.0.1:8002/api/dashboard/overview
```

### 7. Chạy React Dashboard

```powershell
cd D:\Entity-Centric-Aspect-Based-Sentiment-Analysis-at-Scale-cho-Game-Show\dashboard\frontend
npm install   # chỉ cần cho lần đầu hoặc khi thư viện thay đổi
npm run dev
```

Mở địa chỉ được in ra trong terminal.