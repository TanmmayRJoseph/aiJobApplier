import os
import csv
import pdfplumber
import json, time
import urllib.parse
from datetime import datetime
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from urllib.parse import urlparse
from typing import TypedDict, List, Dict
from langgraph.graph import StateGraph, END
from playwright.sync_api import Page, expect
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableConfig
from langchain_google_genai import ChatGoogleGenerativeAI
from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeoutError

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    print("API key loaded successfully!" if GOOGLE_API_KEY else "API key not found!")

llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash-latest",
    temperature=0.5,
    google_api_key=GOOGLE_API_KEY
)
# making sure llm is working add a print statement
print("LLM initialized successfully!")


class AgentState(TypedDict, total=False):
    preferences: Dict  # job_role, location, filters
    job_links: List[str]  # job URLs found on LinkedIn
    job_descriptions: List[str]  # raw JD text scraped from pages
    tailored_resumes: List[str]  # updated resume content or file paths
    cover_letters: List[str]  # generated cover letters
    application_status: List[Dict]  # list of applied or failed jobs
    error_logs: List[str]  # failure reasons
    memory: Dict  # LangChain Memory object or context
    resume_path: str  # ✅ Add this line


# ============= Node Definitions =============
def job_search_node(state: AgentState) -> AgentState:
    new_state = state.copy()
    preferences = new_state.get("preferences", {})

    job_title = preferences.get("job_role", "Software Engineer")
    location = preferences.get("location", "India")
    job_type = preferences.get("job_type", "Full-time")

    encoded_title = urllib.parse.quote(job_title)
    encoded_location = urllib.parse.quote(location)

    search_url = f"https://www.linkedin.com/jobs/search/?keywords={encoded_title}&location={encoded_location}&f_JT={job_type[:1].upper()}"

    job_links: List[str] = []

    try:
        with sync_playwright() as p:
            print("🧠 Launching browser with persistent session...")
            browser = p.chromium.launch(headless=False)
            context = browser.new_context()
            page = context.new_page()

            # STEP 1: Manual Login
            print("🔐 Please log in to LinkedIn in the opened browser window.")
            page.goto("https://www.linkedin.com/login")
            page.wait_for_selector("input[placeholder='Search']", timeout=120_000)

            # STEP 2: Perform job search
            print("🔍 Performing job search...")
            page.goto(search_url)

            # STEP 3: Wait for correct job card selector
            page.wait_for_selector("a.job-card-container__link", timeout=10000)
            print("✅ Job cards found on page.")

            # STEP 4: Scroll to load more jobs
            for _ in range(3):
                page.mouse.wheel(0, 3000)
                time.sleep(2)

            # STEP 5: Extract job links
            job_cards = page.query_selector_all("a.job-card-container__link")
            print(f"🔗 Found {len(job_cards)} job cards.")

            for card in job_cards[:20]:  # Limit to top 20 jobs
                href = card.get_attribute("href")
                if href:
                    full_link = f"https://www.linkedin.com{href}" if href.startswith("/") else href
                    clean_link = full_link.split("?")[0]
                    job_links.append(clean_link)

            new_state["job_links"] = job_links
            print(f"✅ Scraped {len(job_links)} job links.")

            browser.close()

    except Exception as e:
        try:
            page.screenshot(path="error_screenshot.png")
            print("📸 Screenshot saved to error_screenshot.png")
        except:
            print("⚠️ Could not save screenshot.")

        try:
            with open("error_page.html", "w", encoding="utf-8") as f:
                f.write(page.content())
            print("📄 Saved error_page.html for debugging.")
        except:
            print("⚠️ Could not save HTML content.")

        error_msg = f"JobSearchNode Error: {str(e)}"
        print(error_msg)
        new_state.setdefault("error_logs", []).append(error_msg)

    return new_state


def job_description_scraper_node(state: AgentState) -> AgentState:
    new_state = state.copy()
    job_links = new_state.get("job_links", [])
    job_descriptions: List[str] = []

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=False)
            context = browser.new_context()
            page = context.new_page()

            for idx, link in enumerate(job_links):
                try:
                    page.goto(link, timeout=60000)
                    page.wait_for_selector(".show-more-less-html__markup", timeout=10000)

                    html = page.content()
                    soup = BeautifulSoup(html, "html.parser")
                    desc_elem = soup.select_one(".show-more-less-html__markup")
                    job_text = desc_elem.get_text(separator="\n").strip() if desc_elem else "N/A"
                    job_descriptions.append(job_text)

                    print(f"✅ Scraped JD {idx + 1}/{len(job_links)}")

                except Exception as e:
                    job_descriptions.append("ERROR: Failed to scrape JD")
                    error_msg = f"JobDescriptionScraperNode error for {link}: {str(e)}"
                    new_state.setdefault("error_logs", []).append(error_msg)

            browser.close()

        new_state["job_descriptions"] = job_descriptions

    except Exception as e:
        error_msg = f"JobDescriptionScraperNode global error: {str(e)}"
        new_state.setdefault("error_logs", []).append(error_msg)

    return new_state


def read_resume_text(file_path: str) -> str:
    if file_path.endswith(".pdf"):
        with pdfplumber.open(file_path) as pdf:
            return "\n".join(page.extract_text() for page in pdf.pages if page.extract_text())
    elif file_path.endswith(".docx"):
        doc = Document(file_path)
        return "\n".join(p.text for p in doc.paragraphs)
    else:
        raise ValueError("Unsupported file type")


def resume_tailoring_node(state: AgentState) -> AgentState:
    new_state = state.copy()
    job_descriptions = new_state.get("job_descriptions", [])
    resume_path = new_state.get("resume_path")

    if not resume_path:
        error_msg = "❌ Resume path not provided in state['resume_path']"
        new_state.setdefault("error_logs", []).append(error_msg)
        return new_state

    try:
        base_resume = read_resume_text(resume_path)  # Read PDF or DOCX
    except Exception as e:
        error_msg = f"❌ Failed to read resume from {resume_path}: {str(e)}"
        new_state.setdefault("error_logs", []).append(error_msg)
        return new_state

    # Prompt template for Gemini or OpenAI
    prompt_template = PromptTemplate.from_template("""
You are a resume optimization agent.
Rewrite the following resume to better match the job description below.

Job Description:
{job_description}

Original Resume:
{resume}

Focus on tailoring the summary and skills sections. Output only the tailored resume text.
""")

    tailored_resumes = []

    for idx, jd in enumerate(job_descriptions):
        try:
            prompt = prompt_template.format(job_description=jd, resume=base_resume)
            response = llm.invoke(prompt)  # Use Gemini or OpenAI here
            tailored_resumes.append(response.content.strip())
            print(f"✅ Tailored resume {idx + 1}/{len(job_descriptions)}")
        except Exception as e:
            tailored_resumes.append("ERROR: Tailoring failed.")
            error_msg = f"❌ ResumeTailoringNode error for JD {idx + 1}: {str(e)}"
            new_state.setdefault("error_logs", []).append(error_msg)

    new_state["tailored_resumes"] = tailored_resumes
    return new_state


def cover_letter_node(state: AgentState) -> AgentState:
    new_state = state.copy()
    job_descriptions = new_state.get("job_descriptions", [])
    tailored_resumes = new_state.get("tailored_resumes", [])
    cover_letters = []

    prompt_template = PromptTemplate.from_template("""
You are a career assistant helping someone apply for jobs.

Generate a personalized and concise cover letter (around 100–150 words) for the following job based on the tailored resume.

Job Description:
{job_description}

Tailored Resume:
{resume}

Instructions:
- Keep the tone professional and proactive.
- Mention key job requirements and relevant candidate strengths.
- Avoid generic buzzwords and repetition.
- Do not include any headers like “Dear Hiring Manager” or “Sincerely”.
""")

    for idx, (jd, resume) in enumerate(zip(job_descriptions, tailored_resumes)):
        try:
            prompt = prompt_template.format(job_description=jd, resume=resume)
            response = llm.invoke(prompt)
            content = response.content.strip()
            cover_letters.append(content)
            print(f"📩 Generated cover letter {idx + 1}/{len(job_descriptions)}")
        except Exception as e:
            cover_letters.append("ERROR: Failed to generate cover letter.")
            new_state.setdefault("error_logs", []).append(f"CoverLetterNode error for JD {idx + 1}: {str(e)}")

    new_state["cover_letters"] = cover_letters
    return new_state


def application_node(state: AgentState) -> AgentState:
    new_state = state.copy()
    job_links = new_state.get("job_links", [])
    resumes = new_state.get("tailored_resumes", [])
    cover_letters = new_state.get("cover_letters", [])

    try:
        from playwright.sync_api import TimeoutError

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=False)
            context = browser.new_context()
            page = context.new_page()

            print("🔐 Login to LinkedIn before applying...")
            page.goto("https://www.linkedin.com/login")
            page.wait_for_selector("input[placeholder='Search']", timeout=120_000)

            for idx, job_url in enumerate(job_links):
                try:
                    print(f"📄 Navigating to job {idx + 1}: {job_url}")
                    page.goto(job_url)
                    page.wait_for_load_state("domcontentloaded")
                    page.mouse.wheel(0, 800)
                    page.wait_for_timeout(2000)

                    easy_apply_button = page.locator("button.jobs-apply-button").first
                    easy_apply_button.wait_for(timeout=20_000)
                    easy_apply_button.click()

                    print(f"✅ Applied to job {idx + 1}")
                except Exception as e:
                    page.screenshot(path=f"screenshots/job_{idx + 1}.png", full_page=True)
                    with open(f"job_{idx + 1}.html", "w", encoding="utf-8") as f:
                        f.write(page.content())
                    err_msg = f"❌ ApplicationNode error at job {idx + 1} ({job_url}): {str(e)}"
                    print(err_msg)
                    new_state.setdefault("error_logs", []).append(err_msg)

            browser.close()

    except Exception as e:
        err_msg = f"❌ ApplicationNode major error: {str(e)}"
        print(err_msg)
        new_state.setdefault("error_logs", []).append(err_msg)

    return new_state


def extract_company_and_title_from_link(job_link: str):
    """Rudimentary extraction based on LinkedIn URL patterns — can be improved with full scraping."""
    parsed = urlparse(job_link)
    path = parsed.path
    job_id = path.split('/')[-1] if path else "Unknown"
    return f"Job {job_id}", "Unknown Company"


def track_application_node(state: AgentState) -> AgentState:
    new_state = state.copy()
    application_status = new_state.get("application_status", [])
    tailored_resumes = new_state.get("tailored_resumes", [])
    cover_letters = new_state.get("cover_letters", [])

    # Prepare memory log
    memory = new_state.get("memory", [])

    # Path to CSV
    csv_path = "application_log.csv"
    today = datetime.now().strftime("%Y-%m-%d")

    # Write header if file does not exist
    try:
        with open(csv_path, "x", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "Date", "Job Link", "Job Title", "Company",
                "Resume Snippet", "Cover Letter Snippet", "Status"
            ])
    except FileExistsError:
        pass  # Already exists

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        for i, record in enumerate(application_status):
            link = record["job"]
            status = record["status"]

            job_title, company = extract_company_and_title_from_link(link)

            resume_snip = tailored_resumes[i][:200].replace("\n", " ") + "..." if i < len(tailored_resumes) else ""
            cl_snip = cover_letters[i][:200].replace("\n", " ") + "..." if i < len(cover_letters) else ""

            writer.writerow([
                today, link, job_title, company,
                resume_snip, cl_snip, status
            ])

            memory.append({
                "job_link": link,
                "title": job_title,
                "company": company,
                "date": today,
                "status": status
            })

            print(f"📊 Logged application {i + 1}/{len(application_status)} → CSV ✅")

    new_state["memory"] = memory
    return new_state


graph = StateGraph(AgentState)

graph.add_node("job_search", job_search_node)
graph.add_node("job_description_scraper", job_description_scraper_node)
graph.add_node("resume_tailoring", resume_tailoring_node)
graph.add_node("cover_letter", cover_letter_node)
graph.add_node("application", application_node)
graph.add_node("track_application", track_application_node)
# setting entry point
graph.set_entry_point("job_search")
# adding edges between nodes
graph.add_edge("job_search", "job_description_scraper")
graph.add_edge("job_description_scraper", "resume_tailoring")
graph.add_edge("resume_tailoring", "cover_letter")
graph.add_edge("cover_letter", "application")
graph.add_edge("application", "track_application")
graph.add_edge("track_application", END)

# compile the graph
app = graph.compile()

# initial state
initial_state: AgentState = {
    "preferences": {
        "job_role": "Data Scientist",
        "location": "India",
        "filters": {
            "experience_level": "Entry level"
        }
    },
    "resume_path": "free_resume_template_HL_economic.pdf"  # ✅ This line is key
}

final_state = app.invoke(initial_state, config=RunnableConfig(timeout=600_000))  # 10 minutes timeout
