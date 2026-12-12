import json, csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PERFORMANCES = [
"Laviu", "Sao Hạng A", "Tình Đầu Quá Chén", "Anh Em Gọi Là Có Mặt Ngay", "Ngạo Nghễ",
"Trói Em Lại", "Đóa Hồng Chơi Vơi", "Đóa Phù Dung Cuối Cùng", "Colors", "Tràn Bộ Nhớ",
"Airplane Mode", "Tình Cuối Cùng", "Chàng Khờ Thủy Cung", "Quay Đi Quay Lại", "Cứ Mỗi Sáng Anh Lại",
"Lâu Không Gặp", "Khiêu Vũ Dưới Trăng", "Kim Tự Tháp", "Em Không Muốn Một Mình", "Anh Biết Rồi",
"Gọi Cho Anh", "Chân Thành", "SOS", "Anh Trai Nước Việt", "Sau Đêm Nay", "Walk",
"Bao Lời Con Chưa Nói", "Kim Phút Kim Giờ", "Đều Là Của Em", "I'm Thinking About You", "Love Sand",
"Hào Quang", "Người Tình Của Nắng", "Regret", "Ngáo Ngơ", "Ngân Nga", "Cứ Để Anh Ta Rời Đi",
"Catch Me If You Can", "Sóng Vỗ Vỡ Bờ", "Đầu Đội Sừng", "Hít Drama", "Thi Sĩ", "You",
"You Had Me At Hello", "No Far No Star", "Don't Care", "Hút", "Nỗi Đau Ngây Dại", "10/10", "Bảnh", "I.C.O.N"
]
TEMPLATES = [
    "Bài {title} là tiết mục mình thích nhất.",
    "Mình replay tiết mục {title} mấy lần rồi.",
    "Phần trình diễn {title} khiến mình nhớ mãi.",
]
records=[]
for i,title in enumerate(PERFORMANCES,1):
    for j,tpl in enumerate(TEMPLATES,1):
        text=tpl.format(title=title)
        start=text.index(title)
        records.append({
            "comment_id": f"synthetic-atsh-s1-perf-{i:03d}-{j}",
            "text": text,
            "entities": [{"text":title,"start":start,"end":start+len(title),"type":"PERFORMANCE"}],
            "source_type":"synthetic_template",
            "performance_title":title,
            "template_id":j
        })
(ROOT/"data"/"performance_train_additions.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in records),encoding="utf-8")
(ROOT/"data"/"performance_catalog.json").write_text(json.dumps({"season":"Anh Trai Say Hi mùa 1 (2024)","count":len(PERFORMANCES),"performances":PERFORMANCES},ensure_ascii=False,indent=2),encoding="utf-8")
with (ROOT/"data"/"performance_catalog.csv").open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.writer(f); w.writerow(["performance_title","entity_type"]); w.writerows((x,"PERFORMANCE") for x in PERFORMANCES)
# validate spans and labels
for r in records:
    for e in r["entities"]:
        assert r["text"][e["start"]:e["end"]] == e["text"]
        assert e["type"] == "PERFORMANCE"
print(f"performances={len(PERFORMANCES)} records={len(records)}")
