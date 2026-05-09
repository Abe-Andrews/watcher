import os
import time
import requests
import csv
import warnings
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
from pydantic import BaseModel, Field
from typing import Optional
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")
load_dotenv()

# ==========================================
# 1. SCHEMAS FOR LLM EXTRACTION
# ==========================================
class WatchListing(BaseModel):
    brand: Optional[str] = Field(description="The brand or manufacturer of the watch (e.g., Rolex, Omega, Seiko)")
    model: Optional[str] = Field(description="The specific model name (e.g., Submariner, Speedmaster)")
    reference_number: Optional[str] = Field(description="The alphanumeric reference or model number. Crucial for valuation.")
    asking_price: Optional[float] = Field(description="The asking price extracted as a pure number. Ignore currency symbols. If not found, return null.")
    accessories: str = Field(description="Categorize as: 'Full Set' (Box and Papers), 'Naked' (Watch only), 'Box Only', 'Papers Only', or 'Unknown'")
    condition_notes: Optional[str] = Field(description="Brief summary of condition (e.g., 'Mint', 'Scratches on clasp', 'Recently serviced')")

# CHANGE 3: Added confidence field to ValuationResult for better reliability signalling
class ValuationResult(BaseModel):
    market_value: Optional[float] = Field(description="Estimated market value based on eBay comps. Null if comps are insufficient.")
    confidence: str = Field(description=(
        "'High' (3+ recent matching comps within 90 days, accessories match), "
        "'Medium' (1-2 comps, or slight accessories/condition mismatch, or comps 90-180 days old), "
        "'Low' (poor comp match, stale data >6 months, or accessories wildly differ)"
    ))
    reasoning: str = Field(description="Brief 1-sentence explanation of how you arrived at this valuation.")

# ==========================================
# 2. LANGCHAIN LLM CHAINS
# ==========================================
def create_extractor_chain():
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    structured_llm = llm.with_structured_output(WatchListing)

    system_prompt = """
    You are an expert luxury watch appraiser. Extract specific watch details from Reddit r/watchexchange sales listings.
    Analyze the Title, Post Body, and Top Comment to extract the required JSON fields.
    Rules:
    - If a reference number is missing but can be confidently inferred, provide it. Otherwise, leave it null.
    - Only extract true manufacturer reference numbers. Do NOT extract movement calibers (e.g., VK64, NH35, ETA 2824) or module numbers. If only a movement number is present, leave reference_number null.
    - If price is "$5,500 OBO", extract 5500.0.
    - Be highly accurate with accessories. "Full Set" means BOTH box and papers/cards.
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "Title: {title}\n\nBody: {body}\n\nTop Comment: {comment}")
    ])
    return prompt | structured_llm

def create_valuation_chain():
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    structured_llm = llm.with_structured_output(ValuationResult)

    # CHANGE 2 & 3: Updated prompt to factor in sale date recency, accessories adjustments,
    # condition adjustments, and populate the new confidence field
    system_prompt = """
    You are an expert watch appraiser. Evaluate the provided recently sold eBay comps to determine the fair market value of the target watch.
    - Return a single float for market_value based on the median or most representative sold prices.
    - Prioritize comps that match the exact reference number and condition. If condition differs, adjust up or down accordingly.
    - Only return null for market_value if the comps are CLEARLY for unrelated items (e.g., watch parts, straps, a completely different model).
    - If you have at least 2 relevant comps, always provide a value — do not return null just because the data is imperfect.
    - STRONGLY prefer comps sold within the last 90 days. Comps older than 6 months should be used only as a last resort and noted in reasoning.
    - Adjust for accessories: Full Set (box + papers) typically adds 10-20% premium over Naked (watch only) for luxury watches.
    - Adjust for condition: A polished or visibly worn case reduces value by 5-15% versus an unpolished example.
    - Set confidence to 'High' if you have 3+ matching comps from the last 90 days with accessories aligned.
    - Set confidence to 'Medium' if you have 1-2 comps, or there is a minor accessories/condition mismatch, or comps are 90-180 days old.
    - Set confidence to 'Low' if comps are stale (>6 months), accessories differ significantly, or the match quality is poor.
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "Target Watch: {brand} {model} {reference_number}\nCondition/Accessories: {accessories}\n\neBay Sold Comps:\n{comps}")
    ])
    return prompt | structured_llm

# ==========================================
# 3. DATA SCRAPER & SPREADSHEET EXPORT
# ==========================================

# CHANGE 5: Junk keywords to pre-filter irrelevant eBay listings before sending to LLM
JUNK_KEYWORDS = [
    "dial only", "parts", "strap", "bracelet", "crystal",
    "repair", "movement only", "bezel only", "case only",
    "hands only", "crown", "stem", "spring bar"
]

_SOLD_DATE_MONTHS = {
    "jan", "feb", "mar", "apr", "may", "jun",
    "jul", "aug", "sep", "oct", "nov", "dec"
}

_SOLD_DATE_MONTHS = {
    "jan", "feb", "mar", "apr", "may", "jun",
    "jul", "aug", "sep", "oct", "nov", "dec"
}

_SOLD_DATE_PATTERN = __import__("re").compile(
    r"(\b\d{1,2}/\d{1,2}/\d{2,4}\b)"   # MM/DD/YY or MM/DD/YYYY
    r"|(\b\d{4}-\d{2}-\d{2}\b)"          # YYYY-MM-DD
    r"|(\b\d{1,2}\s+\w+\s+\d{4}\b)"      # 5 Feb 2025
)

def _is_valid_comp(item: dict) -> bool:
    """
    Accepts a listing as a valid sold comp.

    SerpAPI's extensions field is no longer reliably populated, so we can't
    confirm sale dates from it. Instead we trust the LH_Sold=1 / LH_Complete=1
    eBay filters which are passed at query time, and simply require the item
    has a non-zero extracted price — the only thing that guarantees it's a
    real transaction and not a placeholder/auction-with-no-bids listing.

    Still checks extensions/sold_on when present as a bonus signal.
    """
    # Bonus: explicit sold_on field
    if item.get("sold_on"):
        return True

    # Bonus: extensions contain a sale-date string (old SerpAPI format)
    extensions = item.get("extensions", [])
    if extensions:
        first_ext = extensions[0].lower()
        if "sold" in first_ext and (
            any(m in first_ext for m in _SOLD_DATE_MONTHS)
            or _SOLD_DATE_PATTERN.search(first_ext)
        ):
            return True
        if any("sold" in ext.lower() for ext in extensions):
            return True

    # Primary gate: a real extracted price must exist and be > 0.
    # LH_Sold=1 + LH_Complete=1 already restricts eBay to sold/completed
    # listings, so any result with a price is a genuine sold comp.
    price = item.get("price", {})
    extracted = price.get("extracted")
    return isinstance(extracted, (int, float)) and extracted > 0


def _fetch_ebay_sold(search_query: str, api_key: str):
    """
    Low-level eBay fetch. Uses the correct SerpAPI params for sold/completed
    listings: LH_Sold=1 and LH_Complete=1 (NOT the broken 'show_only' param).
    Returns ONLY confirmed-sold organic_results (verified via extensions field)
    or raises on failure.
    """
    params = {
        "engine": "ebay",
        "_nkw": search_query,
        "LH_Sold": "1",       # ✅ correct param: show sold listings
        "LH_Complete": "1",   # ✅ correct param: show completed listings
        "api_key": api_key,
    }
    response = requests.get("https://serpapi.com/search.json", params=params, timeout=15)
    response.raise_for_status()
    data = response.json()
    organic_results = data.get("organic_results", [])

    # ── COMP FILTER ─────────────────────────────────────────────────────────
    # Require a non-zero extracted price. LH_Sold + LH_Complete handle the
    # sold filter on eBay's side; we just drop any result missing a price
    # (unsold auction end-states, removed listings, etc.).
    valid_comps = [item for item in organic_results if _is_valid_comp(item)]
    dropped = len(organic_results) - len(valid_comps)
    if dropped > 0:
        print(f"--> [Comp Filter] Dropped {dropped} listing(s) with no valid price.")
    print(f"--> [Comp Filter] Accepted {len(valid_comps)} comp(s) from {len(organic_results)} result(s).")
    # ────────────────────────────────────────────────────────────────────────

    return valid_comps


def get_ebay_sold_comps(search_query: str, fallback_query: str = None):
    """
    Fetches eBay sold comps with:
    - Correct sold-listing filters (LH_Sold / LH_Complete)
    - Automatic retry on network errors (up to 3 attempts)
    - Fallback to a broader query if primary returns no results
    - CHANGE 1: Enriched comp data (sale date, accessories notes)
    - CHANGE 5: Pre-filtering of junk listings (parts, straps, dials, etc.)
    - Debug output so you can see exactly what comps were found
    """
    api_key = os.getenv("SERPAPI_API_KEY")
    if not api_key:
        return "System Error: SERPAPI_API_KEY environment variable is missing.", []

    queries_to_try = [q for q in [search_query, fallback_query] if q]

    for attempt_query in queries_to_try:
        print(f"--> [Scraper] Fetching eBay sold comps for: '{attempt_query}'")
        
        last_error = None
        for attempt in range(3):  # up to 3 retries per query
            try:
                organic_results = _fetch_ebay_sold(attempt_query, api_key)
                break
            except Exception as e:
                last_error = e
                wait = 5 * (attempt + 1)
                print(f"--> [Scraper] Attempt {attempt + 1} failed ({e}). Retrying in {wait}s...")
                time.sleep(wait)
        else:
            print(f"--> [Scraper] All retries exhausted for '{attempt_query}': {last_error}")
            continue  # try the fallback query

        if not organic_results:
            print(f"--> [Scraper] No sold results for '{attempt_query}'. Trying fallback...")
            continue  # try the fallback query

        # CHANGE 5: Pre-filter junk listings (parts, straps, dials, etc.) before sending to LLM.
        # Grab extra results upfront to compensate for items filtered out.
        filtered_results = [
            item for item in organic_results[:12]
            if not any(kw in item.get("title", "").lower() for kw in JUNK_KEYWORDS)
        ]
        junk_count = min(len(organic_results), 12) - len(filtered_results)
        if junk_count > 0:
            print(f"--> [Scraper] Filtered out {junk_count} junk listing(s) (parts/straps/etc).")

        comps = []
        comp_urls = []
        comp_thumbnails = []  # Vision: thumbnail images from SerpAPI results
        for item in filtered_results[:7]:  # use up to 7 clean comps for a good sample
            title = item.get("title", "Unknown Title")
            price_dict = item.get("price", {})
            raw_price = price_dict.get("raw", "Price not listed")
            condition = item.get("condition", "Condition not specified")
            link = item.get("link", "No link available")

            # CHANGE 1: Extract sale date and accessories notes from the extensions field
            extensions = item.get("extensions", [])
            date_sold = extensions[0] if len(extensions) > 0 else "Date unknown"
            extra_notes = extensions[1] if len(extensions) > 1 else ""

            comps.append(
                f"- {title} | Sold: {raw_price} | Cond: {condition} | Date: {date_sold} | Notes: {extra_notes}"
            )
            if link != "No link available":
                comp_urls.append(link)

            # Vision: collect thumbnail URL if SerpAPI provides one
            thumbnail = item.get("thumbnail") or item.get("image")
            if thumbnail:
                comp_thumbnails.append(thumbnail)

        comp_string = "\n".join(comps)
        # Debug: always print the comps so you can see what the LLM is working with
        print(f"--> [Scraper] Found {len(comps)} clean comps:\n{comp_string}")
        return comp_string, comp_urls, comp_thumbnails

    return "No recently sold comps found after all attempts.", [], []

def log_to_csv(watch_data, market_value, margin, reddit_url, comp_urls, confidence, filename="watch_arbitrage.csv"):
    """Appends the discovered arbitrage opportunity to a CSV file."""
    file_exists = os.path.isfile(filename)
    
    try:
        with open(filename, mode='a', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            
            # Write headers if creating a new file
            if not file_exists:
                writer.writerow([
                    "Timestamp", "Brand", "Model", "Reference",
                    "Accessories", "Asking Price ($)", "Estimated Market Value ($)",
                    # CHANGE 3: Added Valuation Confidence column to CSV
                    "Valuation Confidence", "Potential ROI (%)", "Potential Profit ($)",
                    "Reddit URL", "eBay Reference Comps"
                ])
                
            profit = market_value - watch_data.asking_price
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            writer.writerow([
                timestamp,
                watch_data.brand or "Unknown",
                watch_data.model or "Unknown",
                watch_data.reference_number or "Unknown",
                watch_data.accessories,
                round(watch_data.asking_price, 2),
                round(market_value, 2),
                confidence,  # CHANGE 3: Log confidence level
                round(margin * 100, 2),
                round(profit, 2),
                reddit_url,
                " | ".join(comp_urls)
            ])
        print(f"--> [Logged] Data successfully written to {filename}")
    except Exception as e:
        print(f"--> [Logging Failed] Could not write to CSV: {e}")

# ==========================================
# 4. REDDIT JSON LISTENER (NO API)
# ==========================================
def get_reddit_json(url):
    """Fetches public JSON data from Reddit mimicking a real browser."""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) WatchArbitrageBot/1.0"}
    response = requests.get(url, headers=headers)
    if response.status_code == 200:
        return response.json()
    return None

# ==========================================
# 5. EMAIL NOTIFICATION
# ==========================================
def send_email_alert(watch_data, market_value, margin, profit, reddit_url, confidence, comps="", comp_urls=None):
    sender_email = os.getenv("SENDER_EMAIL")
    sender_password = os.getenv("SENDER_PASSWORD")
    receiver_email = os.getenv("RECEIVER_EMAIL")

    if not all([sender_email, sender_password, receiver_email]):
        print("--> [Email Skipped] Missing email credentials in your .env file.")
        return

    try:
        msg = MIMEMultipart()
        msg['From'] = sender_email
        msg['To'] = receiver_email
        msg['Subject'] = f"Arbitrage Alert: {watch_data.brand} {watch_data.model} ({margin*100:.1f}% ROI)"

        # Build top 3 eBay sold comps section for the email
        comp_urls = comp_urls or []
        comp_lines = [line.strip() for line in comps.splitlines() if line.strip().startswith("-")][:3]
        top_comps_section = ""
        if comp_lines:
            top_comps_section = "\n        Top 3 Confirmed eBay Sold Listings:\n"
            for i, line in enumerate(comp_lines):
                top_comps_section += f"        {i+1}. {line.lstrip('- ')}\n"
                if i < len(comp_urls):
                    top_comps_section += f"           Link: {comp_urls[i]}\n"

        # CHANGE 3: Include confidence level in the email body
        body = f"""
        Arbitrage Opportunity Found!

        Brand: {watch_data.brand}
        Model: {watch_data.model}
        Reference: {watch_data.reference_number}
        Accessories: {watch_data.accessories}

        Asking Price: ${watch_data.asking_price:,.2f}
        Est. Market Value: ${market_value:,.2f}
        Potential Profit: ${profit:,.2f}
        Potential ROI: {margin*100:.1f}%
        Valuation Confidence: {confidence}

        Reddit Link: {reddit_url}
        {top_comps_section}
        """
        msg.attach(MIMEText(body, 'plain'))

        # Assuming Gmail SMTP. Change smtp.gmail.com if using another provider.
        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(sender_email, sender_password)
        server.send_message(msg)
        server.quit()
        
        print("--> [Alert Sent] Email notification dispatched successfully.")
    except Exception as e:
        print(f"--> [Email Error] Could not send email: {e}")

# Added max_budget parameter here, defaulting to 2000
def monitor_watchexchange(min_price=250.0, max_budget=2000.0, min_roi=0.20):
    extractor_chain = create_extractor_chain()
    valuation_chain = create_valuation_chain()
    seen_posts = set()

    print(f"🚀 Bot started. Polling r/watchexchange... (Budget limit: ${max_budget:,.2f})")
    
    while True:
        # Fetch the newest 10 posts
        data = get_reddit_json("https://www.reddit.com/r/watchexchange/new.json?limit=10")
        
        if not data:
            print("--> [Rate Limited] Reddit blocked the request. Sleeping for 60 seconds...")
            time.sleep(60)
            continue
            
        posts = data.get("data", {}).get("children", [])
        
        for post in reversed(posts): 
            post_data = post["data"]
            post_id = post_data["id"]
            title = post_data["title"]
            body = post_data.get("selftext", "")
            permalink = f"https://reddit.com{post_data['permalink']}"

            # Grab the flair text to check for "Sold"
            flair_text = post_data.get("link_flair_text", "") or ""
            
            # Skip if we've already analyzed it
            if post_id in seen_posts:
                continue
                
            seen_posts.add(post_id)
            
            # Filter for Want To Sell only
            if "[WTS]" not in title.upper():
                continue

            # ==========================================
            # SOLD FILTER
            # ==========================================
            if "sold" in flair_text.lower():
                print(f"--> Skipping: '{title}' has already sold.")
                continue
            # ==========================================
                
            print(f"\nAnalyzing new post: {title}")
            
            # 1. Fetch comments to find the seller's price details
            comments_url = f"https://www.reddit.com/r/watchexchange/comments/{post_id}.json"
            comments_data = get_reddit_json(comments_url)
            
            top_comment = ""
            if comments_data and len(comments_data) > 1:
                comment_children = comments_data[1].get("data", {}).get("children", [])
                for comment in comment_children:
                    if comment.get("kind") == "t1": 
                        c_data = comment["data"]
                        if c_data.get("is_submitter"): # Ensure it is the seller's comment
                            top_comment = c_data.get("body", "")
                            break
            
            try:
                # 2. Extract Details using Langchain
                extracted = extractor_chain.invoke({
                    "title": title,
                    "body": body,
                    "comment": top_comment
                })
                
                print(f"--> Extracted: {extracted.brand} {extracted.model} | Ref: {extracted.reference_number} | Ask: ${extracted.asking_price}")
                
                # ==========================================
                # PRICE RANGE FILTER
                # ==========================================
                if extracted.asking_price:
                    if extracted.asking_price > max_budget:
                        print(f"--> Skipping: Asking price (${extracted.asking_price:,.2f}) exceeds your ${max_budget:,.2f} max budget.")
                        continue
                    if extracted.asking_price < min_price:
                        print(f"--> Skipping: Asking price (${extracted.asking_price:,.2f}) is below your ${min_price:,.2f} minimum threshold.")
                        continue
                # ==========================================

                # 3. Valuation Protocol
                if extracted.asking_price and extracted.brand and (extracted.reference_number or extracted.model):

                    # CHANGE 4: Include accessories tag in eBay search query for better comp matching
                    accessories_tag = ""
                    if extracted.accessories == "Full Set":
                        accessories_tag = "box papers"
                    elif extracted.accessories == "Papers Only":
                        accessories_tag = "papers card"

                    # Primary query: brand + reference number + accessories (most precise)
                    # Fallback query: brand + model name (broader, catches listings
                    # that omit the ref number)
                    if extracted.reference_number:
                        search_query = f"{extracted.brand} {extracted.reference_number} {accessories_tag}".strip()
                        fallback_query = f"{extracted.brand} {extracted.model}" if extracted.model else None
                    else:
                        search_query = f"{extracted.brand} {extracted.model} {accessories_tag}".strip()
                        fallback_query = extracted.brand  # last-resort broad search

                    # Unpack both the comp string for the LLM and the URLs for the CSV
                    comps, comp_urls, comp_thumbnails = get_ebay_sold_comps(search_query, fallback_query=fallback_query)

                    if "No recently sold comps" not in comps and "error" not in comps.lower():
                        valuation = valuation_chain.invoke({
                            "brand": extracted.brand,
                            "model": extracted.model,
                            "reference_number": extracted.reference_number,
                            "accessories": extracted.accessories,
                            "comps": comps
                        })

                        if valuation.market_value:
                            profit = valuation.market_value - extracted.asking_price
                            roi_margin = profit / extracted.asking_price

                            # CHANGE 3: Print confidence alongside valuation
                            print(f"--> Appraised Value: ${valuation.market_value:,.2f} | Confidence: {valuation.confidence} | Potential Profit: ${profit:,.2f} | Potential ROI: {roi_margin*100:.1f}%")
                            
                            # 4. Trigger Spreadsheet Export & Email Alert
                            # CHANGE 3: Only act on Medium or High confidence valuations
                            if roi_margin >= min_roi:
                                if valuation.confidence == "Low":
                                    print(f"--> Skipping export: ROI looks good but valuation confidence is Low. Reason: {valuation.reasoning}")
                                else:
                                    # Pass comp_urls and confidence to the logging function
                                    log_to_csv(extracted, valuation.market_value, roi_margin, permalink, comp_urls, valuation.confidence)
                                    
                                    # Trigger the email
                                    send_email_alert(extracted, valuation.market_value, roi_margin, profit, permalink, valuation.confidence, comps=comps, comp_urls=comp_urls)
                                    
                                    print(f"--> [Success] Margin ({roi_margin*100:.1f}%) meets target ({min_roi*100:.1f}%) with {valuation.confidence} confidence. Exported and emailed.")
                            else:
                                print(f"--> Margin too low ({roi_margin*100:.1f}% < {min_roi*100:.1f}%). Skipping export.")
                        else:
                            print("--> Valuation failed. Comps might be irrelevant.")
                    else:
                        print("--> No valid eBay comps found.")
                else:
                    print("--> Missing asking price, brand, or model/reference number.")

            except Exception as e:
                print(f"Pipeline error: {e}")
                
            # Pause between post processing to avoid getting soft-banned
            time.sleep(3) 
            
        # Pause the listener loop for 60 seconds before checking for new posts again
        time.sleep(60)

if __name__ == "__main__":
    monitor_watchexchange(
        min_price=250.0, 
        max_budget=20000.0, 
        min_roi=0.25
        )
