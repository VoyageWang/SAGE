---
name: region_crop_read
description: |
  Crop and enlarge image regions so you can visually read text or fine details.
  These tools do NOT perform OCR — they prepare the image for YOU to read.
  Always use the original `image` variable, never a previous crop.
version: 2.4.0
domain_tags: [ocr, text_reading, crop, zoom, detail, coordinate, label, sign, number, word, letter, transcribe, line, paragraph, token]
tools: [code_interpreter]
inputs:
  - image: "PIL.Image - the source image"
  - target: "str - what to find: coordinates, description, or region name"
outputs:
  - enlarged_image: "PIL.Image - the enlarged crop for you to visually read"
triggers:
  - "read the text"
  - "what does the sign say"
  - "what is written on"
  - "read the label"
  - "what number is displayed"
  - "what does it say"
  - "read the number"
  - "read the title"
  - "identify the word"
  - "zoom into the region"
  - "text located at"
  - "bounding box"
  - "identify the characters"
  - "read the writing"
  - "what is the text"
  - "what is the name"
  - "read the letters"
  - "license plate"
  - "transcribe the line"
  - "transcribe the paragraph"
  - "full text"
  - "line beginning with"
  - "line starts with"
  - "paragraph opening with"
  - "paragraph starts with"
  - "shortest word"
  - "longest word"
---

# Region Crop & Read (v2.4)

## When to Use
- **Task patterns**: Reading text, labels, signs, numbers, license plates, watermarks, small print
- **Visual signals**: Small text, distant details, high-resolution images with localized information

## HOW THIS WORKS
The component functions **crop and enlarge** a region, then **display** it.
They do NOT return text — they return an enlarged PIL Image object.
**YOU read the text visually** from the displayed output image, then report it in `<answer>`.

## CRITICAL RULES
1. **Use a consistent source image**. Normally use `image` (the original image variable) as the first argument. If you explicitly create a restored/transformed image such as `rotated` or `restored` to fix orientation, use that transformed image for all later crops and estimate coordinates on that transformed view. NEVER pass a previous crop or enlarged result.
2. **After calling a function, look at the output image** and read the text yourself. Do not try to extract text from the return value — it is a PIL Image, not a string. `print(result)` shows `<PIL.Image...>`, not text.
3. **If the text is unclear**, adjust coordinates and call again with a tighter or shifted bbox.
4. **Always import matplotlib** if you write manual code: `import matplotlib.pyplot as plt`
5. **Do not answer from memory or generic context**. Only report text/details that are visible in the enlarged crop.
6. **Preserve exact visible text**. Keep casing, accents, singular/plural form, punctuation, and digits. Do not normalize, translate, or "correct" text to what you expect.

## Strategy
1. **Estimate** where the text is in 0-1000 coordinates
2. **Zoom**: Call `zoom_and_show(image, bbox)` — it crops + auto-enlarges + displays
3. **Read**: Look at the displayed enlarged image and read the text
4. **Retry** if needed: adjust bbox and call again (max 3 attempts)

## REQUIRED WORKFLOW
1. If target location is known, crop and enlarge it before answering.
2. If target location is unknown, first use a broad crop/grid scan or request/location context; do not guess text from scene semantics.
3. If the task refers to "the paragraph that starts with X" or "the line/bullet that starts with X", locate the exact start phrase X first. Isolate that unit only. A nearby line containing X later is not valid. Stop before the next bullet, heading, line item, or paragraph; do not include neighboring text in counts.
4. If you rotate/flip/mirror the image to make text readable, do not switch back to `image` for the next crop. Crop from the transformed variable and choose coordinates in that transformed orientation.
5. For full-text requests, transcribe the complete visible span from the requested start phrase through the natural boundary. Include continuation lines in the same paragraph, label, address block, or caption; do not stop after the first line.
6. For shortest/longest word or token questions, first transcribe the full target line, then choose from the visible tokens on that line. Count numeric tokens as tokens unless the prompt explicitly says alphabetic words only. Return the exact visible token form.
7. For close answer options, zoom the exact discriminative substring or detail.
8. Only answer text/details that are visible in the enlarged output.

**Stopping conditions**:
- Text/detail is readable enough → return `final: FOUND` with the visible text/detail and a concise crop cue. If option mapping is explicitly requested, return the matching option text/letter in `answer`.
- Text/detail remains unreadable after distinct crops → return `final: UNCERTAIN` with the best visible substring or `unreadable`; do not invent.

## Ambiguous Text Protocol
- If two answer options differ by a suffix or one character (for example "frankfurt" vs "frankfurter", "Diocese" vs "Diocess"), zoom tighter on the word ending before answering.
- Read character by character for the disputed segment.
- If the visible text is incomplete, return the visible substring plus uncertainty, not an unrelated option letter.

## Tool Templates

Prefer a short public component call. Copy and adapt one of these textual tool calls instead of writing a long custom script.

- **Canonical one-line tool call** (fastest/safest format):
  `<tool_call>{"name":"code_interpreter","arguments":{"code":"from components.text_reader import zoom_and_show; enlarged = zoom_and_show(image, (100, 100, 900, 900))"}}</tool_call>`

- **Quick zoom** (when you know approximate location):
  ```python
  from components.text_reader import zoom_and_show
  # bbox = (x1, y1, x2, y2) in 0-1000 coords — ALWAYS use `image`, not a crop
  enlarged = zoom_and_show(image, (x1, y1, x2, y2))
  # Now LOOK at the displayed image and read the text visually
  # Do NOT print(enlarged) — it shows <PIL.Image...>, not text
  ```

- **Two-stage zoom** (when unsure about exact location):
  ```python
  from components.text_reader import two_stage_zoom
  # First shows a broad crop for verification, then a tight enlarged crop
  enlarged = two_stage_zoom(image, (x1, y1, x2, y2))
  # Look at both displayed images: broad to verify location, enlarged to read text
  ```

- **Manual crop + enlarge** (full control):
  ```python
  from components.smart_crop import crop_and_enlarge
  # crop_and_enlarge also auto-enlarges — use `image`, not a previous crop
  enlarged = crop_and_enlarge(image, (x1, y1, x2, y2), margin=0.05)
  # Read the text from the displayed enlarged image
  ```

## Watch Out For
- **Return values are PIL Images, not text.** `print(enlarged)` shows `<PIL.Image ...>`, not text content. You must visually read the displayed image.
- **Do NOT call** `image.gettext()`, `image['key']`, `image.description` — these do not exist on PIL Images.
- **Do NOT chain crops**: `zoom_and_show(enlarged, ...)` is WRONG. Use `zoom_and_show(image, ...)` for normal images, or `zoom_and_show(restored, ...)` / `zoom_and_show(rotated, ...)` after an orientation transform.
- Do not invent text that is not visible. If the text is still unreadable after 3 distinct attempts, return the best visible substring or `unreadable`.
- For count-in-text questions, count only inside the requested text span. If a start phrase is given, do not count words in the next bullet/paragraph.
- For "line beginning with X", do not answer from a line that only contains X in the middle. Find the line whose first visible tokens match X.
- For "full text of paragraph/opening with X", include all visible lines in the same block until the next natural boundary. Address or label blocks may include name, street, city/state/ZIP, and nearby continuation lines.
- For shortest/longest word questions, do not silently discard digits. If the line contains `2`, `20`, or similar numeric tokens, include them in the token comparison unless the task says "alphabetic word".
- Do not substitute uppercase/plural/corrected spelling for what is visible. Return the exact visible form, including accents such as `é`.
- After orientation recovery, coordinates from the original image no longer point to the same visual location. Re-estimate the bbox on the displayed transformed image before cropping.
- If the first crop misses the target, shift your bbox estimate significantly (not just ±10 units) and try again.
- For very small text (license plates, tiny labels): the auto-enlarge will use 10x factor.
- Read character by character for ambiguous text (0 vs O, 1 vs l, V vs U).
