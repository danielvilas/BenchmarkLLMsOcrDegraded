# Dataset: `raw/dataset/full_ds.csv`

Ground truth of the benchmark. It says, for each newspaper page, whether the page reports a **drought**
(`sequía`) and, if it does, which **impacts** it mentions. The page text itself is not in this file: it is in
`raw/dataset/json/`, and the original scans are in `raw/dataset/PDF/`.

The dataset is not committed to git (see `.gitignore`).

## Contents of `raw/dataset/`

| Path | Content |
|---|---|
| `full_ds.csv` | ground truth: one row per page and location (see "Rows and pages") |
| `json/<file_name>.json` | the page's OCR text, in the format CIENA_LLM reads (2397 files, 34 MB) |
| `PDF/<file_name>.pdf` | the page as published: scanned image plus OCR text layer (2397 files, 1.4 GB) |

Every `file_name` in the CSV has exactly one JSON and one PDF, and there are no other files.

## Source

Pages of two Spanish regional newspapers from Extremadura, taken from a digital newspaper archive:

| Newspaper | Pages | With drought | Without drought |
|---|---|---|---|
| *Extremadura* | 1207 | 591 | 616 |
| *Hoy* | 1190 | 585 | 605 |
| **Total** | **2397** | **1176** | **1221** |

The pages range from 1923 to 1993, most of them from the 1940s and the 1970s–80s:

| Years | 1920s | 1930s | 1940s | 1950s | 1960s | 1970s | 1980s | 1990s |
|---|---|---|---|---|---|---|---|---|
| Pages | 40 | 161 | 367 | 178 | 145 | 742 | 748 | 16 |

The text was produced by OCR on old scans, so it is often degraded: broken words, wrong characters,
columns mixed up. This is the input the models received; they did not see the images.

## File format

Comma-separated, UTF-8, with a header row. 2442 rows and 10 columns:

| Column | Type | Meaning |
|---|---|---|
| `file_name` | text | page ID; the name of its JSON and PDF files (see "Page ID") |
| `has_sequia` | `True` / `False` | the page reports a drought (detection label) |
| `agrocultura` (sic) | `0` / `1` | impact on agriculture |
| `ganaderia` | `0` / `1` | impact on livestock |
| `hidrologia` | `0` / `1` | impact on hydrology (water resources) |
| `energia` | `0` / `1` | impact on energy |
| `news_date` | `DD/MM/YYYY` | date transcribed by the annotators; **unreliable**, see "Dates" |
| `ubicacion` | text | place the row refers to; empty in pages without drought |
| `latitud`, `longitud` | decimal degrees | coordinates of `ubicacion`; often empty |

The column names are in Spanish, as in the source; `agrocultura` is spelled as in the file.

### Page ID (`file_name`)

`<newspaper>_<YYYY>_<MM>_<DD>_page_<NNNN>[_<EDITION>]`, for example `hoy_1980_10_07_page_0001_MER`.

- `<newspaper>`: `extremadura` or `hoy`.
- `<YYYY>_<MM>_<DD>`: publication date of the issue. `DD` is `00` for pages from a **monthly PDF**, a file
  with a whole month (76 rows, all *Hoy*: 1935, 1936 and 1939).
- `<NNNN>`: page number in the issue (or in the monthly PDF).
- `<EDITION>`: only in *Hoy*, the edition or supplement the page belongs to; 73 *Hoy* pages have no suffix.

  | Code | Meaning | Pages |
  |---|---|---|
  | `BAD` | Badajoz edition | 624 |
  | `CAC` | Cáceres edition | 371 |
  | `MER` | Mérida edition | 108 |
  | `SUP` | Sunday supplement | 10 |
  | `DEP` | *Deportes* (sports) | 3 |
  | `SUB` | another supplement | 1 |

### Page JSON

A schema.org `NewsArticle`:

```json
{
  "@context": "https://schema.org/",
  "@type": "NewsArticle",
  "headline": "hoy 1989-8-24 page 23",
  "articleBody": "<OCR text of the whole page>",
  "datePublished": "1989-08-24T00:00:00+01:00",
  "mainEntityOfPage": {"@id": "https://not-existent.example.com/"}
}
```

- `articleBody` holds the OCR text: about 12,900 characters per page on average (median 11,980, maximum 32,270).
- 4 pages, none of them with drought, have an empty `articleBody`: `hoy_1944_04_11_page_0002_BAD`,
  `hoy_1945_04_10_page_0004_CAC`, `hoy_1945_11_22_page_0002_BAD` and `hoy_1946_10_16_page_0002_BAD`.
- `datePublished` matches the date in `file_name`, except in monthly PDFs, where it is set to the 15th of the month.

### Page PDF

Every PDF has one page. Its scan is a single image covering the whole page (one page, a JPEG 2000 file, has two);
the OCR text sits on top of it. Measured by `scripts/04_page_quality.py`, which writes the values per page to
`data/ocr_quality/page_quality.csv` and a summary to `data/ocr_quality/report.md`:

| Property | Values (pages) |
|---|---|
| Format | JPEG 1937, CCITT fax (black and white) 459, JPEG 2000 1 |
| Colour mode and depth | RGB 24 bits per pixel 1196, gray 8 bits 742, bilevel 1 bit 459 |
| Effective resolution | 150 dpi 2212, 300 dpi 184, 100 dpi 1 (pixels over the printed page size; the JPEG header always says 150) |
| Size | median 1746 × 2536 pixels (from 1072 × 1516 to 4774 × 6381) |
| Digitization year | 2006 2, 2007 1081, 2008 109, 2009 284, 2010 263, 2011 12, unknown 646 |

The digitization year is the year of the PDF creation date, written by the scanning/OCR software (ABBYY FineReader,
OmniPage, PDFlib, Proco). 645 PDFs were re-saved by `pypdf` (their `/Producer`), which dropped that date; one more
has the invalid year 0000.

## Rows and pages

**A row is a page and a location, not a page.** A page that reports drought in several places can have one row
per place, each with the impacts reported for that place:

- 2442 rows, 2397 distinct pages.
- 44 pages, all with drought, have more than one row: 43 have 2 and `hoy_1945_01_17_page_0002_BAD` has 3.
  The rows of a page are always consecutive.
- In 25 of them the labels differ between rows, for example:

  | `file_name` | `ubicacion` | Labels |
  |---|---|---|
  | `hoy_1934_03_09_page_0006_BAD` | Zahinos | agriculture, livestock |
  | `hoy_1934_03_09_page_0006_BAD` | Cáceres | none |

- In 4 pages the rows are identical in every column, location included.
- `has_sequia` is always the same in all the rows of a page.

Counted by row, detection is exactly balanced (1221 with drought, 1221 without). Counted by page it is 1176 / 1221
(49% / 51%), because the extra rows all belong to pages with drought.

## Labels

**Detection** (`has_sequia`): 1176 pages with drought, 1221 without.

**Impacts** (only in rows with drought; in rows without drought all four are `0`):

| Label | Positive rows | Positive pages |
|---|---|---|
| `agrocultura` (agriculture) | 313 | 308 |
| `ganaderia` (livestock) | 254 | 251 |
| `hidrologia` (hydrology) | 354 | 345 |
| `energia` (energy) | 23 | 23 |

"Positive pages" counts a page as positive if any of its rows is.

Number of impacts per page with drought:

| Impacts | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Pages | 510 | 454 | 164 | 47 | 1 |

A drought page with no impact (510 pages, 43%) means "drought reported, but none of these four impacts", not
missing annotation. `energia` is rare: any metric for it rests on 23 pages.

## Dates

`news_date` should match the publication date. It does in 2311 rows, and in the 76 rows of monthly PDFs year and
month match. It is not reliable:

- 2 rows have `-`: `hoy_1972_05_21_page_0011_CAC` and `extremadura_1989_09_06_page_0048`.
- 30 rows are **later** than the publication date, which is impossible for a published item. The month or the
  day was mistyped: for example, six pages of August 1989 are dated October 1989.
- 23 rows are **earlier**: two with 1984 instead of 1989, the rest between 1 and 61 days before.
- All 53 wrong dates and the 2 missing ones are in rows with drought.
- No date has a bad format or does not exist (such as 31/04).
- In monthly PDFs, `news_date` has day `00` in 55 rows and a specific day in 21.

The publication date in `file_name` is the reliable one. The analysis code uses it (as `publication_date`) and
ignores `news_date`. Details in `notebooks/raw_dates.ipynb`.

## Locations

`ubicacion`, `latitud` and `longitud` describe where the drought or impact happened. They are not used by either
task.

- Empty in every row without drought, and in 15 rows with drought.
- 245 distinct names, mostly towns of Extremadura: Cáceres (257 rows), Badajoz (95), Plasencia (78), Valencia de
  Alcántara (73). Some are regions or wider areas: Extremadura (60), Provincia de Cáceres (27), Valle del Jerte (26),
  España (10).
- Names are not normalised: spelling and case vary (`Badajoz` / `badajoz`, `Zahinos` / `Zahínos`), and there are typos
  (`Povincia de Cáceres`, `Malpartid de Cáceres`).
- 192 rows have a name but no coordinates, mostly regions and provinces.
- 8 rows have coordinates outside Extremadura, probably wrong geocoding (for example, the 3 rows of `La Vera`).

## How the benchmark uses it

The analysis builds one dataset per task from this file (`scripts/01_build_task_datasets.py`):

| Task | Rows | Columns |
|---|---|---|
| detection | 2397, one per page | `file_name`, `publication_date`, `has_sequia` |
| classification | 1176, one per page with drought | `file_name`, `publication_date`, `agrocultura`, `ganaderia`, `hidrologia`, `energia` |

- **One row per page**, because the model reads the whole page and answers once. When a page has several rows, they
  are merged and the impacts are the **union** of those rows: everything reported anywhere on the page.
  The merged rows are listed in `data/checks/task_dataset_dropped_rows.csv` and analysed in
  `notebooks/duplicate_rows.ipynb`.
- `publication_date` comes from `file_name`, not from `news_date`.
- The JSON and PDF files of each page are copied unchanged.

`scripts/02_check_task_datasets.py` checks that the task datasets match this file.
