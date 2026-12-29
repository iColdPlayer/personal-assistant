import json
import re
import urllib.parse
import urllib.request
from pathlib import Path
from ddgs import DDGS
from langchain_core.tools import tool

from agents.utils.schemas import ReadJobPostInput, SearchJobsInput

HEADERS = {"User-Agent": "Mozilla/5.0"}

# region & platform blocker
BASE_DIR = Path(__file__).parent
BLOCKED_PLATFORMS = set(json.loads((BASE_DIR / "blocked_platforms.json").read_text(encoding="utf-8")))
BLOCKED_REGIONS = set(json.loads((BASE_DIR / "blocked_regions.json").read_text(encoding="utf-8")))

# 3. Positive signals that Indonesia / APAC candidates are actually allowed
ALLOWED_REGION_TERMS = (
    "worldwide",
    "anywhere",
    "global",
    "apac",
    "asia",
    "southeast asia",
    "sea",
    "indonesia",
    "remote - global",
    "work from anywhere",
)


DEAD_PAGE_MARKERS = (
    "job not found",
    "no longer available",
    "no longer accepting applications",
    "position has been filled",
    "this job has closed",
    "page not found",
    "404",
)


def _fetch_json(url: str) -> dict:
  req = urllib.request.Request(url, headers=HEADERS)
  with urllib.request.urlopen(req, timeout=10) as resp:
    return json.loads(resp.read().decode("utf-8"))


def _clean_html(html_text: str) -> str:
  if not html_text:
    return ""
  soup = BeautifulSoup(html_text, "html.parser")
  return re.sub(r"\n{3,}", "\n\n", soup.get_text(separator="\n")).strip()


def _is_blocked_company(company: str, url: str = "", text: str = "") -> bool:
  blob = f"{company} {url} {text}".lower()
  return any(
      re.search(rf"\b{re.escape(bad)}\b", blob) for bad in BLOCKED_COMPANIES
  )


def _is_apac_eligible(location_text: str, description: str = "") -> bool:
  loc = (location_text or "").lower().strip()
  full = f"{loc} {(description or '')[:2500].lower()}"

  if any(term in full for term in BLOCKED_REGION_TERMS):
    return False
  if any(ok in loc for ok in ALLOWED_REGION_TERMS):
    return True
  if loc in ("", "remote", "fully remote", "100% remote"):
    return any(ok in full for ok in ALLOWED_REGION_TERMS)
  return False


def _is_within_30_days(date_val) -> bool:
  """Check ISO date string or Unix timestamp is within the last 30 days."""
  if not date_val:
    return False
  cutoff = datetime.now(timezone.utc) - timedelta(days=30)
  try:
    if isinstance(date_val, (int, float)):
      dt = datetime.fromtimestamp(date_val, tz=timezone.utc)
    else:
      dt = datetime.fromisoformat(str(date_val).replace("Z", "+00:00"))
      if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt >= cutoff
  except Exception:
    return False


def _is_individual_ats_post(url: str) -> bool:
  u = url.lower()
  if any(
      bad in u
      for bad in ("/search", "/browse", "/category", "/tag/", "?q=", "/jobs/")
  ):
    return False
  if "greenhouse.io/" in u and re.search(r"/jobs/\d+", u):
    return True
  if "jobs.lever.co/" in u and re.search(r"/[0-9a-f-]{20,}", u):
    return True
  if "https://ashbyhq.com" in u and re.search(r"/[0-9a-f-]{20,}", u):
    return True
  return False


def _verify_live_ats_post(hit: dict) -> dict | None:
  """Fetch the actual ATS URL to prove it is NOT a 404/closed job and extract real details."""
  url = hit.get("href", "")
  title = hit.get("title", "")
  if not url or not _is_individual_ats_post(url):
    return None
  if _is_blocked_company("", url, title):
    return None

  try:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=8) as resp:
      if resp.status != 200:
        return None
      final_url = resp.geturl()
      # If ATS redirected back to generic careers home page, the job is closed
      if not _is_individual_ats_post(final_url):
        return None
      html = resp.read().decode("utf-8", errors="replace")

    text = _clean_html(html)
    low = text.lower()
    if len(text) < 250 or any(m in low[:1000] for m in DEAD_PAGE_MARKERS):
      return None
    if not _is_apac_eligible("remote", text):
      return None

    return {
        "type": "DIRECT_COMPANY_ATS (VERIFIED LIVE)",
        "title": title,
        "location": "Remote (APAC / Worldwide)",
        "posted": "Within last 30 days",
        "details": text[:1000],
        "apply_url": final_url,
    }
  except Exception:
    return None


@tool(args_schema=SearchJobsInput)
def search_jobs(role: str, limit: int = 8) -> str:
  """Search ONLY verified, live 100% remote jobs posted in the last 30 days and open to Indonesia / APAC / Worldwide candidates."""
  results = []
  seen_urls = set()
  q_encoded = urllib.parse.quote(role)

  # --- SOURCE 1: Direct Company ATS (Past Month Only + Live HTTP 200 Verification) ---
  ats_query = (
      f'"{role}" ("worldwide" OR "anywhere" OR "APAC" OR "Asia" OR "Indonesia")'
      ' "remote" (site:boards.greenhouse.io OR site:jobs.lever.co OR'
      " site:https://ashbyhq.com)"
  )
  try:
    raw_hits = list(DDGS().text(ats_query, timelimit="m", max_results=12) or [])
    with ThreadPoolExecutor(max_workers=6) as pool:
      for verified in pool.map(_verify_live_ats_post, raw_hits):
        if verified and verified["apply_url"] not in seen_urls:
          seen_urls.add(verified["apply_url"])
          results.append(verified)
  except Exception:
    pass

  # --- SOURCE 2: Himalayas Live API (Last 30 Days + Strict APAC/Worldwide Filter) ---
  try:
    himalayas_url = (
        f"https://himalayas.app{q_encoded}&limit=30"
    )
    data = _fetch_json(himalayas_url)
    for j in data.get("jobs", []):
      if not _is_within_30_days(j.get("pubDate")):
        continue
      url = j.get("applicationLink") or j.get("guid") or ""
      company = j.get("companyName", "")
      title = j.get("title", "")
      restrictions = j.get("locationRestrictions") or []
      loc_str = ", ".join(restrictions) if restrictions else "Worldwide"
      clean_desc = _clean_html(j.get("description", ""))

      if not url or url in seen_urls:
        continue
      if _is_blocked_company(company, url, title):
        continue
      if not _is_apac_eligible(loc_str, clean_desc):
        continue

      seen_urls.add(url)
      min_sal, max_sal = j.get("minSalary"), j.get("maxSalary")
      salary = (
          f"{min_sal:,}-{max_sal:,} {j.get('currency', 'USD')}"
          if min_sal
          else "Not listed"
      )
      results.append({
          "type": "DIRECT_POSTING",
          "company": company,
          "title": title,
          "location": loc_str,
          "salary": salary,
          "posted": str(j.get("pubDate", ""))[:10],
          "details": clean_desc[:1000],
          "apply_url": url,
      })
  except Exception:
    pass

  # --- SOURCE 3: Remotive Live API (Last 30 Days + Strict APAC/Worldwide Filter) ---
  try:
    remotive_url = (
        f"https://remotive.com{q_encoded}&limit=30"
    )
    data = _fetch_json(remotive_url)
    for j in data.get("jobs", []):
      if not _is_within_30_days(j.get("publication_date")):
        continue
      url = j.get("url", "")
      company = j.get("company_name", "")
      title = j.get("title", "")
      loc_str = j.get("candidate_required_location", "")
      clean_desc = _clean_html(j.get("description", ""))

      if not url or url in seen_urls:
        continue
      if _is_blocked_company(company, url, title):
        continue
      if not _is_apac_eligible(loc_str, clean_desc):
        continue

      seen_urls.add(url)
      results.append({
          "type": "DIRECT_POSTING",
          "company": company,
          "title": title,
          "location": loc_str,
          "salary": j.get("salary") or "Not listed",
          "posted": str(j.get("publication_date", ""))[:10],
          "details": clean_desc[:1000],
          "apply_url": url,
      })
  except Exception:
    pass

  results.sort(key=lambda x: 0 if "ATS" in x.get("type", "") else 1)

  if not results:
    return (
        f"No live APAC/Worldwide remote jobs posted in the last 30 days found"
        f" for '{role}'. Try a broader single keyword like 'Python' or"
        " 'Backend'."
    )

  return json.dumps(results[:limit], indent=2)


@tool(args_schema=ReadJobPostInput)
def read_job_post(url: str) -> str:
  """Fetch and read the full job description, requirements, and application questions from a specific job URL."""
  try:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=12) as resp:
      html = resp.read().decode("utf-8", errors="replace")
    text = _clean_html(html)
    return text[:6000] if text else "Could not extract text from this URL."
  except Exception as e:
    return f"Failed to load job post: {e}"


JOB_TOOLS = [search_jobs, read_job_post]
