# Job Application Automation Project

This project is designed to automate the job application process by leveraging natural language processing (NLP) and web scraping techniques. The project uses a state machine to navigate through the job search, resume tailoring, cover letter generation, and application submission process.

## Overview

The project consists of several nodes that work together to automate the job application process:

1. **Job Search Node**: Searches for job openings on LinkedIn based on user preferences (job title, location, job type).
2. **Resume Tailoring Node**: Tailors the user's resume to match the job description using NLP techniques.
3. **Cover Letter Generation Node**: Generates a cover letter based on the job description and tailored resume.
4. **Application Submission Node**: Submits the application to the job opening on LinkedIn.
5. **Tracking Node**: Tracks the application status and logs the results to a CSV file.

## Requirements

* Python 3.8+
* Playwright library for web scraping
* LangChain library for NLP tasks
* Google API key for language model integration
* LinkedIn account for job search and application submission

## Usage

1. Clone the repository and install the required libraries using `pip install -r requirements.txt`.
2. Set up a LinkedIn account and obtain a Google API key.
3. Update the `config.py` file with your LinkedIn credentials and Google API key.
4. Run the project using `python main.py`.

## Notes

* This project is for educational purposes only and should not be used for actual job applications without proper authorization.
* The project uses a rudimentary approach to extract company and job title information from LinkedIn URLs, which may not always be accurate.
* The project assumes that the user has a resume in PDF or DOCX format, which is used for tailoring and application submission.