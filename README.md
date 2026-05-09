# ⌚ WatchExchange Arbitrage Bot

An automated bot that monitors [r/watchexchange](https://www.reddit.com/r/watchexchange/) for underpriced luxury watch listings, cross-references real eBay sold comps, and alerts you to profitable buy-and-resell opportunities — all powered by GPT-4o-mini.

---

## How It Works

1. **Polls r/watchexchange** every 60 seconds for new `[WTS]` (Want To Sell) posts.
2. **Extracts listing details** (brand, model, reference number, asking price, accessories, condition) using an LLM chain.
3. **Filters by budget** — skips posts outside your configured min/max price range.
4. **Fetches eBay sold comps** via SerpAPI, pre-filtering junk listings (parts, straps, dials, etc.).
5. **Appraises fair market value** using a second LLM chain that adjusts for accessories, condition, and comp recency.
6. **Assigns a confidence score** (High / Medium / Low) to each valuation.
7. **Logs opportunities** that meet your ROI target (Medium/High confidence only) to a CSV file and fires an email alert.

---

## Features

- **Structured LLM extraction** — Pydantic schemas ensure clean, typed output from the model.
- **Smart eBay comp search** — Primary query uses brand + reference number; falls back to brand + model name if needed. Accessories tags (e.g. "box papers") are included in the search for better matching.
- **Junk listing filter** — Automatically drops parts, straps, bezels, dials, and other non-watch comps before they reach the LLM.
- **Valuation confidence** — Rated High/Medium/Low based on number of comps, recency (90-day threshold), and accessories alignment.
- **Low-confidence suppression** — Good ROI on a Low confidence valuation? The bot skips the alert so you only act on reliable data.
- **Email alerts** — Rich HTML-style plain-text emails include the top 3 eBay sold comps with direct links.
- **CSV logging** — Every flagged opportunity is appended to `watch_arbitrage.csv` with timestamps, profit, ROI, confidence, and source links.
- **Rate-limit handling** — Automatic retries with exponential backoff on eBay scraping; graceful sleep on Reddit rate limits.

---

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/your-username/watchexchange-arbitrage-bot.git
cd watchexchange-arbitrage-bot
```

### 2. Install dependencies

```bash
pip install requests pydantic langchain langchain-openai python-dotenv
```

### 3. Configure environment variables

Create a `.env` file in the project root:

```env
# Required
OPENAI_API_KEY=your_openai_api_key
SERPAPI_API_KEY=your_serpapi_api_key

# Optional — email alerts will be skipped if these are missing
SENDER_EMAIL=your_gmail@gmail.com
SENDER_PASSWORD=your_gmail_app_password
RECEIVER_EMAIL=alerts@yourdomain.com
```

> **Gmail users:** Use an [App Password](https://support.google.com/accounts/answer/185833), not your regular account password.

### 4. Run the bot

```bash
python main.py
```

---

## Configuration

Edit the `monitor_watchexchange()` call at the bottom of `main.py` to set your thresholds:

```python
monitor_watchexchange(
    min_price=250.0,    # Ignore listings below this asking price
    max_budget=20000.0, # Ignore listings above this asking price
    min_roi=0.25        # Minimum ROI to trigger a CSV log + email (0.25 = 25%)
)
```

---

## Output

### Console
```
🚀 Bot started. Polling r/watchexchange... (Budget limit: $20,000.00)

Analyzing new post: [WTS] Rolex Submariner 126610LN Full Set $14,500
--> Extracted: Rolex Submariner | Ref: 126610LN | Ask: $14500.0
--> [Scraper] Fetching eBay sold comps for: 'Rolex 126610LN box papers'
--> [Comp Filter] Accepted 6 comp(s) from 8 result(s).
--> Appraised Value: $16,800.00 | Confidence: High | Potential Profit: $2,300.00 | Potential ROI: 15.9%
--> Margin too low (15.9% < 25.0%). Skipping export.
```

### CSV (`watch_arbitrage.csv`)
| Timestamp | Brand | Model | Reference | Accessories | Asking Price | Est. Market Value | Valuation Confidence | Potential ROI (%) | Potential Profit ($) | Reddit URL | eBay Reference Comps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2025-06-01 14:32:11 | Rolex | Daytona | 116500LN | Full Set | 24000.00 | 32500.00 | High | 35.42 | 8500.00 | reddit.com/... | ebay.com/... |

---

## Dependencies

| Package | Purpose |
|---|---|
| `langchain` / `langchain-openai` | LLM orchestration and structured output |
| `pydantic` | Data validation schemas |
| `requests` | Reddit JSON API + SerpAPI HTTP calls |
| `python-dotenv` | `.env` file loading |
| `smtplib` (stdlib) | Email delivery |
| `csv` (stdlib) | Opportunity logging |

---

## API Keys Required

| Service | Free Tier? | Link |
|---|---|---|
| OpenAI | Pay-per-use | [platform.openai.com](https://platform.openai.com) |
| SerpAPI | 100 free searches/month | [serpapi.com](https://serpapi.com) |

---

## Disclaimer

This tool is for informational and educational purposes only. Watch resale involves real financial risk. Always do your own research before making a purchase. The bot's valuations are AI-generated estimates based on recent eBay comps and should not be treated as financial advice.
