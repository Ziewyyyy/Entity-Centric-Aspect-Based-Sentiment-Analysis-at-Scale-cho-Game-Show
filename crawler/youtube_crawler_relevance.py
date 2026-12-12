import argparse
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError


ROOT = Path(__file__).resolve().parents[1]
VIDEO_FILE = ROOT / "crawler" / "performance_videos.json"
OUTPUT_DIR = ROOT / "data" / "raw" / "performance"

# Default videos to crawl when no explicit --video-id is supplied.
NEW_VIDEO_IDS = [
    "qKTqFeRb43w",
]


def build_youtube_client():
    """Initialize YouTube Data API v3 client lazily from .env."""
    load_dotenv(ROOT / ".env")
    api_key = os.getenv("YOUTUBE_API_KEY")
    if not api_key:
        raise ValueError("YOUTUBE_API_KEY not found in .env")
    return build("youtube", "v3", developerKey=api_key)


def get_video_info(youtube, video_id):
    response = youtube.videos().list(
        part="snippet",
        id=video_id,
    ).execute()

    items = response.get("items", [])
    if not items:
        raise ValueError(f"Video not found: {video_id}")

    snippet = items[0]["snippet"]
    return {
        "video_title": snippet["title"],
        "channel_title": snippet["channelTitle"],
    }


def crawl_video(youtube, video, limit=100, order="relevance"):
    video_id = video["video_id"].strip()
    info = get_video_info(youtube, video_id)

    print("\n==============================")
    print(f"VIDEO: {info['video_title']}")
    print(f"VIDEO ID: {video_id}")
    print(f"LIMIT: {limit}")
    print("==============================")

    comments = []
    seen_ids = set()
    page_token = None

    while len(comments) < limit:
        try:
            params = {
                "part": "snippet",
                "videoId": video_id,
                "maxResults": min(100, limit - len(comments)),
                "order": order,
                "textFormat": "plainText",
            }
            if page_token:
                params["pageToken"] = page_token

            response = youtube.commentThreads().list(**params).execute()
        except HttpError as error:
            print(f"API error: {error}")
            break

        items = response.get("items", [])
        if not items:
            break

        for item in items:
            comment = item["snippet"]["topLevelComment"]
            snippet = comment["snippet"]
            comment_id = comment["id"]

            if comment_id in seen_ids:
                continue

            seen_ids.add(comment_id)
            record = {
                "comment_id": comment_id,
                "video_id": video_id,
                "video_title": info["video_title"],
                "channel_title": info["channel_title"],
                "show": video["show"],
                "season": video["season"],
                "video_type": video["video_type"],
                "source": "youtube",
                "text": snippet["textDisplay"],
                "author": snippet.get("authorDisplayName"),
                "like_count": snippet.get("likeCount", 0),
                "published_at": snippet["publishedAt"],
                "updated_at": snippet.get("updatedAt"),
                "parent_id": None,
            }
            comments.append(record)

            if len(comments) >= limit:
                break

        print(f"Collected: {len(comments)}/{limit}")
        next_page_token = response.get("nextPageToken")
        if not next_page_token or next_page_token == page_token:
            break

        page_token = next_page_token
        time.sleep(0.3)

    return comments


def save_jsonl(comments, video_id, output_dir=OUTPUT_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{video_id}.jsonl"

    with open(output_path, "w", encoding="utf-8") as file:
        for comment in comments:
            file.write(json.dumps(comment, ensure_ascii=False) + "\n")

    print(f"Saved: {output_path}")
    return output_path


def crawl_to_jsonl(limit=100, video_ids=None, output_dir=OUTPUT_DIR, video_file=VIDEO_FILE, order="relevance"):
    """Crawl configured YouTube videos and save JSONL files for Kafka Producer."""
    if limit < 1:
        raise ValueError("limit must be greater than 0")

    youtube = build_youtube_client()
    with open(video_file, "r", encoding="utf-8") as file:
        config = json.load(file)

    configured_videos = {
        item["video_id"].strip(): item
        for item in config.get("videos", [])
        if item.get("video_id")
    }
    target_ids = list(dict.fromkeys(video_ids)) if video_ids else NEW_VIDEO_IDS
    if video_ids:
        # Allow an explicitly supplied video ID even if it is not yet in
        # performance_videos.json; use safe metadata defaults for labeling.
        videos_to_crawl = []
        for requested_id in target_ids:
            metadata = configured_videos.get(requested_id, {})
            videos_to_crawl.append({
                "video_id": requested_id,
                "show": metadata.get("show", "Anh Trai Say Hi"),
                "season": metadata.get("season", "1"),
                "video_type": metadata.get("video_type", "PERFORMANCE"),
            })
    else:
        videos_to_crawl = [
            item for item in config.get("videos", [])
            if item.get("video_id", "").strip() in set(target_ids)
        ]

    saved_paths = []
    total = 0
    processed_videos = 0
    processed_ids = set()

    print("\n====================================")
    print("CRAWLING NEW PERFORMANCE VIDEOS")
    print("====================================")

    for video in videos_to_crawl:
        video_id = video["video_id"].strip()
        if video_id in processed_ids:
            continue

        processed_ids.add(video_id)
        video = {**video, "video_id": video_id}

        try:
            comments = crawl_video(youtube, video, limit=limit, order=order)
            path = save_jsonl(comments, video_id, output_dir=output_dir)
            saved_paths.append(path)
            total += len(comments)
            processed_videos += 1
        except (HttpError, ValueError, KeyError) as error:
            print(f"Skipping video {video_id}: {error}")

    print("\n====================================")
    print("CRAWLING COMPLETED")
    print("====================================")
    print(f"Videos processed: {processed_videos}")
    print(f"Total comments: {total}")
    print(f"Output directory: {output_dir}")
    print("====================================")
    return saved_paths


def main():
    parser = argparse.ArgumentParser(description="Crawl YouTube comments into JSONL.")
    parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Maximum comments per video",
    )
    parser.add_argument(
        "--video-id",
        action="append",
        help="Optional video ID to crawl (defaults to NEW_VIDEO_IDS)",
    )
    parser.add_argument(
        "--order",
        choices=["relevance", "time"],
        default="relevance",
        help="Comment order: relevance (top comments) or time (newest first)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory to store output JSONL files",
    )
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be greater than 0")

    crawl_to_jsonl(limit=args.limit, video_ids=args.video_id, output_dir=args.output_dir, order=args.order)


if __name__ == "__main__":
    main()
