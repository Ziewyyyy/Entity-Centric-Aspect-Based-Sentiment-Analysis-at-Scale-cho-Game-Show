"""Read-only check of comments visible to the YouTube API and crawler state."""
import argparse
import json
import os
from datetime import datetime, timedelta
from pathlib import Path

import httplib2
from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video-id", required=True)
    p.add_argument("--text", required=True, help="A distinctive part of your comment")
    p.add_argument("--pages", type=int, default=3, choices=range(1, 11))
    p.add_argument("--state-file", type=Path, default=Path("state/dashboard_crawler_state.json"))
    args = p.parse_args()
    needle = args.text.strip().casefold()
    if not needle:
        p.error("--text must not be empty")
    load_dotenv(Path.cwd() / ".env")
    key = os.getenv("YOUTUBE_API_KEY")
    if not key:
        print("ERROR: YOUTUBE_API_KEY not found")
        return 1
    try:
        state = json.loads(args.state_file.read_text(encoding="utf-8-sig")) if args.state_file.exists() else {}
        video = state.get(args.video_id, {})
        seen = set(video.get("seen", []))
        watermark = video.get("watermark")
        cutoff = datetime.fromisoformat(watermark.replace("Z", "+00:00")) - timedelta(hours=24) if watermark else None
    except (ValueError, OSError, TypeError, AttributeError) as e:
        print("STATE_ERROR:", type(e).__name__)
        return 1
    print("VIDEO:", args.video_id)
    print("STATE_WATERMARK_UTC:", watermark)
    print("STATE_SEEN_IDS:", len(seen))
    print("CRAWLER_CUTOFF_UTC:", cutoff)
    youtube = build("youtube", "v3", developerKey=key, http=httplib2.Http(timeout=20), cache_discovery=False)
    token = None
    total = 0
    found = 0
    try:
        for page in range(1, args.pages + 1):
            params = dict(part="snippet", videoId=args.video_id, maxResults=100,
                          order="time", textFormat="plainText")
            if token:
                params["pageToken"] = token
            response = youtube.commentThreads().list(**params).execute(num_retries=1)
            items = response.get("items", [])
            token = response.get("nextPageToken")
            total += len(items)
            print("PAGE:", page, "RECEIVED:", len(items), "HAS_NEXT:", bool(token))
            for i, item in enumerate(items):
                top = item["snippet"]["topLevelComment"]
                s = top["snippet"]
                txt = s.get("textOriginal", s.get("textDisplay", ""))
                published = datetime.fromisoformat(s["publishedAt"].replace("Z", "+00:00"))
                if page == 1 and i < 5:
                    print("LATEST:", s["publishedAt"], txt.replace("\n", " ")[:160])
                if needle not in txt.casefold():
                    continue
                found += 1
                if top["id"] in seen:
                    status = "ALREADY_SEEN"
                elif cutoff and published < cutoff:
                    status = "OLDER_THAN_CUTOFF"
                elif not watermark:
                    status = "NO_STATE_FIRST_CONTINUE_WILL_CREATE_BASELINE"
                else:
                    status = "ELIGIBLE_NEW_COMMENT"
                print("MATCH:", top["id"], "PUBLISHED_UTC:", s["publishedAt"], "STATUS:", status)
                print("TEXT:", txt)
            if not token:
                break
    except HttpError as e:
        # Do not print the exception URI: it can contain the API key.
        try:
            reason = json.loads(e.content)["error"]["errors"][0]["reason"]
        except (ValueError, TypeError, KeyError, IndexError):
            reason = "unknown"
        print("API_ERROR:", e.resp.status, reason)
        return 1
    except (OSError, httplib2.HttpLib2Error) as e:
        print("NETWORK_ERROR:", type(e).__name__)
        return 1
    print("TOTAL_SCANNED:", total, "MATCHES:", found)
    if not found:
        print("NOT_FOUND_IN_SCANNED_TOP_LEVEL_COMMENTS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
