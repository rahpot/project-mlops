from base64 import b64encode
from io import BytesIO

from PIL import Image, ImageOps


def thumbnail_data(path, size):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((size, size))
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=88)
    return b64encode(buffer.getvalue()).decode("ascii")


def write_gallery(output, query_path, results):
    query_thumbnail = thumbnail_data(query_path, 600)
    cards = [f"""
        <li class="query">
          <img src="data:image/jpeg;base64,{query_thumbnail}" alt="Фото запроса">
          <p class="query-label">Фото запроса</p>
        </li>"""]
    for image_id, path, score in results:
        thumbnail = thumbnail_data(path, 480)
        cards.append(f"""
        <li>
          <img src="data:image/jpeg;base64,{thumbnail}" alt="Фото из каталога, ID {image_id}">
          <p class="score">{score:.4f}</p>
          <p class="id">ID {image_id}</p>
        </li>""")

    output.write_text("""<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Похожие фотографии</title>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; background: #f5f3ef; color: #242620; font: 16px system-ui, sans-serif; }
    main { max-width: 1360px; margin: auto; padding: clamp(20px, 5vw, 64px); }
    h1 { margin: 0; font-size: clamp(28px, 5vw, 48px); }
    main > p { margin: 8px 0 24px; color: #535950; }
    ol { display: grid; grid-template-columns: minmax(180px, 1.25fr) repeat(5, minmax(144px, 1fr));
         align-items: start;
         gap: 12px; list-style: none; overflow-x: auto; margin: 0; padding: 0 0 8px; }
    li { background: white; border: 1px solid #dedfd7; border-radius: 12px; overflow: hidden; }
    img { display: block; width: 100%; aspect-ratio: 3 / 4; object-fit: contain; background: #eeeee9; }
    .query { border-color: #87917f; }
    .query-label { margin: 12px 14px; font-weight: 650; }
    .score { margin: 12px 14px 2px; font-size: 22px; font-weight: 650; font-variant-numeric: tabular-nums; }
    .id { margin: 0 14px 12px; color: #535950; font-size: 13px; }
  </style>
</head>
<body>
  <main>
    <h1>Похожие фотографии</h1>
    <p>После фото запроса — пять результатов в порядке убывания косинусного сходства</p>
    <ol>
""" + "".join(cards) + """
    </ol>
  </main>
</body>
</html>
""", encoding="utf-8")
