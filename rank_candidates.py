import os
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
import re
import csv
import json
import pickle
import argparse
from datetime import datetime
import numpy as np
from sentence_transformers import SentenceTransformer

# Define non-production job titles that should be rejected
NON_PRODUCTION_TITLES = {
    "HR Manager", "Content Writer", "Sales Executive", "Marketing Manager",
    "Accountant", "Graphic Designer", "Customer Support",
    "Mechanical Engineer", "Civil Engineer", "Operations Manager",
    "Business Analyst", "Project Manager"
}

# Define domain mismatch titles
REJECTED_DOMAINS = {"HR Manager", "Content Writer", "Sales Executive", "Marketing Manager", "Graphic Designer", "AI Research Engineer", "Senior Applied Scientist"}

# Product company industries in the dataset
PRODUCT_INDUSTRIES = {
    "Software", "Fintech", "E-commerce", "SaaS", "AI/ML", 
    "AdTech", "EdTech", "Conglomerate", "Paper Products", 
    "Food Delivery", "Transportation", "Insurance Tech"
}

# Consulting / IT Services companies that are rejected if the candidate has worked ONLY at them
CONSULTING_FIRMS = {
    "Infosys", "Wipro", "TCS", "Capgemini", "HCL", "Accenture", 
    "Cognizant", "Tech Mahindra", "Mphasis", "Genpact AI"
}

# Predefined list of Indian cities and key countries/locations to match in JD
KNOWN_LOCATIONS = [
    "Bhubaneswar", "Noida", "Hyderabad", "Jaipur", "Bangalore", 
    "Kolkata", "Indore", "Pune", "Chennai", "Delhi", "Trivandrum", 
    "Ahmedabad", "Chandigarh", "Coimbatore", "Vizag", "Mumbai",
    "India", "USA", "Australia", "Canada", "UK", "Germany", "Singapore", "UAE"
]

def parse_job_description(jd_text):
    """
    Rule-based JD parser. Extracts required/preferred skills, locations, 
    and experience range from the JD text without using an LLM.
    """
    jd_lower = jd_text.lower()
    
    # 1. Extract experience range
    min_exp = 4 # default minimum
    max_exp = 100
    exp_matches = re.findall(r'\b(\d+)\s*(?:-|to)\s*(\d+)\s*(?:years?|yrs?)\b', jd_lower)
    if exp_matches:
        min_exp = int(exp_matches[0][0])
        max_exp = int(exp_matches[0][1])
    else:
        exp_plus = re.findall(r'\b(\d+)\+\s*(?:years?|yrs?)\b', jd_lower)
        if exp_plus:
            min_exp = int(exp_plus[0])
            
    # 2. Extract locations
    preferred_locations = []
    for loc in KNOWN_LOCATIONS:
        if re.search(r'\b' + re.escape(loc.lower()) + r'\b', jd_lower):
            preferred_locations.append(loc)
            
    # 3. Extract required & preferred skills
    sections = re.split(r'(required|requirements|must\s+have|qualifications|preferred|nice\s+to\s+have|pluses|desired|desired\s+skills)', jd_lower)
    
    required_text = jd_lower
    preferred_text = ""
    
    if len(sections) > 1:
        for i in range(1, len(sections), 2):
            header = sections[i]
            content = sections[i+1]
            if any(kw in header for kw in ["required", "requirements", "must", "qualifications"]):
                required_text += " " + content
            elif any(kw in header for kw in ["preferred", "nice", "plus", "desired"]):
                preferred_text += " " + content

    COMMON_TECH_SKILLS = {
        "python", "sql", "spark", "airflow", "kafka", "dbt", "snowflake", "kubernetes", "docker",
        "aws", "gcp", "azure", "milvus", "qdrant", "pinecone", "faiss", "weaviate", "vector db", 
        "vector database", "elasticsearch", "solr", "retrieval", "ranking", "recommendation", 
        "search", "embeddings", "nlp", "llm", "llms", "fine-tuning", "lora", "gans", "pytorch",
        "tensorflow", "scikit-learn", "numpy", "pandas", "java", "scala", "c++", "golang",
        "react", "angular", "node.js", "javascript", "typescript", "git", "ci/cd", "devops",
        "terraform", "databricks", "hadoop", "hive", "redshift", "bigquery", "postgres", "mongodb"
    }
    
    required_skills = []
    preferred_skills = []
    
    for skill in COMMON_TECH_SKILLS:
        skill_esc = re.escape(skill)
        if re.search(r'\b' + skill_esc + r'\b', required_text):
            required_skills.append(skill)
        elif re.search(r'\b' + skill_esc + r'\b', preferred_text) or re.search(r'\b' + skill_esc + r'\b', jd_lower):
            if skill not in required_skills:
                preferred_skills.append(skill)

    preferred_skills = [s for s in preferred_skills if s not in required_skills]
    
    if not required_skills:
        for skill in COMMON_TECH_SKILLS:
            if re.search(r'\b' + re.escape(skill) + r'\b', jd_lower):
                required_skills.append(skill)
                
    if not required_skills:
        required_skills = ["python"]

    parsed_jd = {
        "required_skills": required_skills,
        "preferred_skills": preferred_skills,
        "exp_range": [min_exp, max_exp],
        "preferred_locations": preferred_locations,
        "disqualifiers": ["marketing-only", "sales-only", "hr-only", "research-only", "consulting-only"]
    }
    return parsed_jd


def generate_candidate_reasoning(cand, rank, score, jd_required_skills, matched_req_skills):
    """
    Generates a natural, fact-based 1-2 sentence justification for the candidate's rank.
    Acknowledges specific facts, JD connection, and honest concerns.
    Uses multiple template structures to ensure variety.
    """
    prof = cand.get('profile', {})
    signals = cand.get('redrob_signals', {})
    history = cand.get('career_history', [])
    
    exp = prof.get('years_of_experience', 0)
    title = prof.get('current_title', 'Software/ML Professional')
    
    exp_str = f"{exp:.1f} years of experience"
    
    if matched_req_skills:
        skills_str = "strong match in " + ", ".join(matched_req_skills[:2])
    else:
        skills_str = "adjacent technical background"
        
    product_duration = sum(h.get('duration_months', 0) for h in history if h.get('industry') in PRODUCT_INDUSTRIES)
    total_duration = sum(h.get('duration_months', 0) for h in history)
    product_ratio = product_duration / total_duration if total_duration > 0 else 0.0
    
    if product_ratio > 0.7:
        product_str = "robust product company background"
    elif product_ratio > 0.2:
        product_str = "mix of startup and consulting experience"
    else:
        product_str = "primarily service-oriented experience"
        
    github = signals.get('github_activity_score', -1)
    response_rate = signals.get('recruiter_response_rate', 0.0)
    
    behavior_parts = []
    if github > 40:
        behavior_parts.append("active GitHub contributions")
    if response_rate > 0.7:
        behavior_parts.append("high responsiveness to recruiters")
    
    last_active_str = signals.get('last_active_date')
    if last_active_str:
        try:
            active_dt = datetime.strptime(last_active_str, "%Y-%m-%d")
            ref_dt = datetime.strptime("2026-06-01", "%Y-%m-%d")
            days = (ref_dt - active_dt).days
            if days <= 30:
                behavior_parts.append("recently active profile")
        except:
            pass
            
    if behavior_parts:
        behavior_str = "with " + " and ".join(behavior_parts[:2])
    else:
        behavior_str = "with standard platform engagement"
        
    concern_parts = []
    notice = signals.get('notice_period_days', 0)
    if notice >= 90:
        concern_parts.append(f"long notice period ({notice} days)")
    if not signals.get('verified_phone'):
        concern_parts.append("unverified contact details")
        
    avg_tenure = total_duration / len(history) if history else 0.0
    if avg_tenure < 15 and len(history) > 1:
        concern_parts.append("higher job mobility (average tenure < 15 months)")
        
    edu_tiers = [e.get('tier') for e in cand.get('education', []) if e.get('tier')]
    if edu_tiers and all(t == 'tier_4' for t in edu_tiers):
        concern_parts.append("education from a lower-tier college")
        
    if concern_parts:
        concern_str = "though note " + " and ".join(concern_parts[:2])
    else:
        concern_str = "with no significant profile concerns"

    template_idx = hash(cand['candidate_id']) % 4
    
    if rank <= 15:
        if template_idx == 0:
            reason = f"Top-tier candidate bringing {exp_str} as a {title}, showing {skills_str}. Built on a {product_str} {behavior_str}."
        elif template_idx == 1:
            reason = f"Excellent fit with {exp_str} and a {product_str}. Strong match in {skills_str} and backed by a {behavior_str}."
        elif template_idx == 2:
            reason = f"Highly relevant {title} offering {exp_str} and {skills_str}. Shows {behavior_str} across a {product_str}."
        else:
            reason = f"Distinguished {title} with {exp_str} and a {product_str}. Demonstrates {skills_str} and is {behavior_str}."
    elif rank <= 70:
        if template_idx == 0:
            reason = f"Strong candidate with {exp_str} and {skills_str}. Solid fit with {product_str}, {concern_str}."
        elif template_idx == 1:
            reason = f"Matches key JD elements with {exp_str} and {skills_str}. Combines a {product_str} {behavior_str}; {concern_str}."
        elif template_idx == 2:
            reason = f"Reliable {title} with {exp_str} matching the JD's focus on {skills_str}. {behavior_str}, {concern_str}."
        else:
            reason = f"Matches required skills like {skills_str} with {exp_str} in a {product_str}. {behavior_str}, {concern_str}."
    else:
        if template_idx == 0:
            reason = f"Adjacent candidate with {exp_str} and partial match on {skills_str}. {concern_str}."
        elif template_idx == 1:
            reason = f"Passable candidate offering {exp_str} and a {product_str}. Match is weaker on skills, and has {concern_str}."
        elif template_idx == 2:
            reason = f"Technical profile with {exp_str} showing some skill overlap. Includes {concern_str} but retained for basic match."
        else:
            reason = f"Included as a cutoff filler with {exp_str} and a {product_str}. Limited skill match and has {concern_str}."
            
    return reason


def main():
    parser = argparse.ArgumentParser(description="RED_ROB Candidate Ranking Pipeline")
    parser.add_argument("--candidates", type=str, default="candidates.jsonl", help="Path to candidates.jsonl")
    parser.add_argument("--preloads", type=str, default="preloads", help="Path to preloads folder containing indexes and embeddings")
    parser.add_argument("--jd", type=str, required=True, help="Raw Job Description text or path to a text file containing the JD")
    parser.add_argument("--out", type=str, default="submission.csv", help="Path to output CSV file")
    parser.add_argument("--ref-date", type=str, default="2026-06-01", help="Reference date for last active calculation")
    parser.add_argument("--model-name", type=str, default="BAAI/bge-large-en-v1.5", help="SentenceTransformer model name")
    
    args = parser.parse_args()
    
    print("Starting RED_ROB Online Ranking Pipeline...")
    start_time = datetime.now()
    
    # -------------------------------------------------------------
    # Step 1: Parse JD
    # -------------------------------------------------------------
    print("\n--- Step 1: Parsing Job Description ---")
    jd_content = args.jd
    if os.path.exists(jd_content):
        if jd_content.endswith(".docx"):
            import zipfile
            import xml.etree.ElementTree as ET
            import sys
            try:
                with zipfile.ZipFile(jd_content) as docx:
                    xml_content = docx.read('word/document.xml')
                root = ET.fromstring(xml_content)
                ns = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
                paragraphs = []
                for p in root.findall('.//w:p', ns):
                    texts = [t.text for t in p.findall('.//w:t', ns) if t.text]
                    if texts:
                        paragraphs.append("".join(texts))
                jd_content = "\n".join(paragraphs)
            except Exception as e:
                print(f"Error parsing .docx file: {e}")
                sys.exit(1)
        else:
            with open(jd_content, 'r', encoding='utf-8') as f:
                jd_content = f.read()
            
    parsed_jd = parse_job_description(jd_content)
    print("Parsed Job Description:")
    print(f"  Required Skills: {parsed_jd['required_skills']}")
    print(f"  Preferred Skills: {parsed_jd['preferred_skills']}")
    print(f"  Experience Range: {parsed_jd['exp_range']}")
    print(f"  Preferred Locations: {parsed_jd['preferred_locations']}")

    # -------------------------------------------------------------
    # Step 2: Hard Filter (100k -> Clean Pool)
    # -------------------------------------------------------------
    print("\n--- Step 2: Running Hard Filters & Deduplication ---")
    ref_date = datetime.strptime(args.ref_date, "%Y-%m-%d")
    
    clean_pool = {}
    
    total_scanned = 0
    exp_filtered = 0
    domain_filtered = 0
    only_consulting_filtered = 0
    inactivity_filtered = 0
    logical_filtered = 0
    honeypot_filtered = 0
    twins_deduped = 0
    
    with open(args.candidates, 'r', encoding='utf-8') as f:
        for idx, line in enumerate(f):
            total_scanned += 1
            cand = json.loads(line)
            cid = cand['candidate_id']
            prof = cand.get('profile', {})
            signals = cand.get('redrob_signals', {})
            history = cand.get('career_history', [])
            skills = cand.get('skills', [])
            edu = cand.get('education', [])
            
            # A. Experience filter: Reject < 4 years
            exp = prof.get('years_of_experience', 0)
            if exp < 4:
                exp_filtered += 1
                continue
                
            # B. Domain mismatch & Non-production titles
            current_title = prof.get('current_title', '')
            if current_title in REJECTED_DOMAINS or current_title in NON_PRODUCTION_TITLES:
                domain_filtered += 1
                continue
                
            # C. Reject candidates who have worked ONLY at consulting firms
            if history:
                all_consulting = all(h.get('company') in CONSULTING_FIRMS for h in history)
                if all_consulting:
                    only_consulting_filtered += 1
                    continue
                
            # D. Severe inactivity: last_active > 180 days
            active_date_str = signals.get('last_active_date')
            if active_date_str:
                try:
                    active_date = datetime.strptime(active_date_str, "%Y-%m-%d")
                    days_inactive = (ref_date - active_date).days
                    if days_inactive > 180:
                        inactivity_filtered += 1
                        continue
                except:
                    pass
            else:
                inactivity_filtered += 1
                continue
                
            # E. Strict logical violations (traps)
            signup_date_str = signals.get('signup_date')
            if signup_date_str and active_date_str and signup_date_str > active_date_str:
                logical_filtered += 1
                continue
                
            sal = signals.get('expected_salary_range_inr_lpa', {})
            sal_min = sal.get('min')
            sal_max = sal.get('max')
            if sal_min is not None and sal_max is not None and sal_min > sal_max:
                logical_filtered += 1
                continue
                
            # F. Honeypot check: Krutrim / Sarvam AI founding date violation (started before 2023)
            has_founding_violation = False
            for h in history:
                comp = h.get('company')
                s_date = h.get('start_date')
                if comp in ['Sarvam AI', 'Krutrim'] and s_date:
                    try:
                        year = int(s_date.split('-')[0])
                        if year < 2023:
                            has_founding_violation = True
                            break
                    except:
                        pass
            if has_founding_violation:
                honeypot_filtered += 1
                continue
                
            # Honeypot check: Advanced/expert proficiency but 0 duration
            has_zero_dur_expert = False
            for s in skills:
                prof_level = s.get('proficiency')
                dur = s.get('duration_months', -1)
                if prof_level in ['advanced', 'expert'] and dur == 0:
                    has_zero_dur_expert = True
                    break
            if has_zero_dur_expert:
                honeypot_filtered += 1
                continue
                
            # G. Career Twins Deduplication
            hist_parts = []
            for h in history:
                hist_parts.append((h.get('company'), h.get('title'), h.get('duration_months'), h.get('description')))
            career_sig = (prof.get('anonymized_name'), tuple(hist_parts))
            career_sig_hash = hash(str(career_sig))
            
            github = signals.get('github_activity_score', -1)
            github_norm = max(0.0, github) / 100.0
            response_rate = signals.get('recruiter_response_rate', 0.0)
            open_to_work = 1.0 if signals.get('open_to_work_flag') else 0.0
            notice = signals.get('notice_period_days', 0)
            notice_norm = 1.0 - (notice / 180.0)
            completeness = signals.get('profile_completeness_score', 0.0) / 100.0
            
            behavioral_score = (
                0.3 * response_rate + 
                0.2 * open_to_work + 
                0.2 * completeness + 
                0.15 * github_norm + 
                0.15 * notice_norm
            )
            
            if career_sig_hash in clean_pool:
                twins_deduped += 1
                existing_score = clean_pool[career_sig_hash][2]
                if behavioral_score > existing_score:
                    clean_pool[career_sig_hash] = (cand, idx, behavioral_score)
            else:
                clean_pool[career_sig_hash] = (cand, idx, behavioral_score)

    print(f"Scanned: {total_scanned} candidates")
    print(f"  Filtered by Experience < 4: {exp_filtered}")
    print(f"  Filtered by Title Domain Mismatch: {domain_filtered}")
    print(f"  Filtered by Only-Consulting experience: {only_consulting_filtered}")
    print(f"  Filtered by Inactivity > 180d: {inactivity_filtered}")
    print(f"  Filtered by Logical Errors (signup, salary): {logical_filtered}")
    print(f"  Filtered by Honeypot checks (impossible profiles): {honeypot_filtered}")
    print(f"  Deduplicated Career Twins: {twins_deduped}")
    print(f"Total candidates in clean pool: {len(clean_pool)}")

    # -------------------------------------------------------------
    # Step 3: BM25 Retrieval (Clean Pool -> Top 5000)
    # -------------------------------------------------------------
    print("\n--- Step 3: Running BM25 Retrieval ---")
    bm25_pkl_path = os.path.join(args.preloads, "bm25_index.pkl")
    print(f"Loading preloaded BM25 index: {bm25_pkl_path}...")
    with open(bm25_pkl_path, 'rb') as pf:
        bm25_data = pickle.load(pf)
    bm25_obj = bm25_data['bm25']
    
    query_text = " ".join(parsed_jd['required_skills'] + parsed_jd['preferred_skills'])
    query_tokens = [t.lower() for t in re.findall(r'\b\w+\b', query_text)]
    print(f"Query tokens for BM25: {query_tokens}")
    
    print("Computing BM25 scores...")
    all_bm25_scores = bm25_obj.get_scores(query_tokens)
    
    clean_candidates_scored = []
    for career_hash, (cand, line_idx, beh_score) in clean_pool.items():
        score = all_bm25_scores[line_idx]
        clean_candidates_scored.append({
            "candidate": cand,
            "line_index": line_idx,
            "bm25_score": float(score),
            "beh_score": beh_score
        })
        
    clean_candidates_scored.sort(key=lambda x: (-x['bm25_score'], x['line_index']))
    
    top_5000 = clean_candidates_scored[:5000]
    print(f"Selected top {len(top_5000)} candidates via BM25 retrieval.")
    print(f"BM25 Score range: {top_5000[0]['bm25_score']:.3f} to {top_5000[-1]['bm25_score']:.3f}")

    # -------------------------------------------------------------
    # Step 4: Dense Retrieval (Top 5000 -> Top 1000)
    # -------------------------------------------------------------
    print("\n--- Step 4: Running Dense Retrieval ---")
    embeddings_path = os.path.join(args.preloads, "candidate_embeddings.npy")
    print(f"Loading precomputed candidate embeddings: {embeddings_path}...")
    all_candidate_embeddings = np.load(embeddings_path)
    
    import time
    print(f"Loading local SentenceTransformer model: {args.model_name}...")
    max_retries = 30
    for attempt in range(max_retries):
        try:
            model = SentenceTransformer(args.model_name, device="cpu")
            break
        except Exception as e:
            print(f"  Attempt {attempt+1}/{max_retries} failed: {e}")
            if attempt == max_retries - 1:
                raise e
            print("  Waiting 5 seconds before retrying...")
            time.sleep(5)
    
    bge_query_prefix = "Represent this sentence for searching relevant passages: "
    full_query_text = bge_query_prefix + jd_content
    print("Encoding Job Description...")
    query_embedding = model.encode([full_query_text], normalize_embeddings=True)[0]
    
    indices = [c['line_index'] for c in top_5000]
    cand_embeddings = all_candidate_embeddings[indices]
    
    print("Computing cosine similarity scores...")
    dense_similarities = np.dot(cand_embeddings, query_embedding)
    
    for i, c in enumerate(top_5000):
        c['dense_score'] = float(dense_similarities[i])
        
    top_5000.sort(key=lambda x: (-x['dense_score'], x['line_index']))
    
    top_1000 = top_5000[:1000]
    print(f"Selected top {len(top_1000)} candidates via Dense Semantic Retrieval.")
    print(f"Dense Similarity range: {top_1000[0]['dense_score']:.3f} to {top_1000[-1]['dense_score']:.3f}")

    # -------------------------------------------------------------
    # Step 5: Feature Scoring (Top 1000 Candidates)
    # -------------------------------------------------------------
    print("\n--- Step 5: Running Deep Feature Scoring ---")
    
    max_dense = max(c['dense_score'] for c in top_1000)
    min_dense = min(c['dense_score'] for c in top_1000)
    max_bm25 = max(c['bm25_score'] for c in top_1000)
    min_bm25 = min(c['bm25_score'] for c in top_1000)
    
    w_dense = 0.25      # Dense Similarity
    w_bm25 = 0.15       # BM25 Score
    w_skills = 0.20     # Skill Match Score
    w_relevance = 0.15  # Career Relevance Score
    w_product = 0.10    # Product Company Score
    w_stability = 0.05  # Stability Score
    w_behavioral = 0.05 # Behavioral Signals Score
    w_education = 0.05  # Education Tier Score
    
    scored_candidates = []
    
    for c in top_1000:
        cand = c['candidate']
        prof = cand.get('profile', {})
        skills = cand.get('skills', [])
        history = cand.get('career_history', [])
        edu = cand.get('education', [])
        signals = cand.get('redrob_signals', {})
        
        # 1. Normalize Dense & BM25
        dense_norm = (c['dense_score'] - min_dense) / (max_dense - min_dense + 1e-6)
        bm25_norm = (c['bm25_score'] - min_bm25) / (max_bm25 - min_bm25 + 1e-6)
        
        # 2. Skill Match Score (required and preferred)
        cand_skill_names = {s.get('name', '').lower() for s in skills}
        
        req_matched_list = []
        for s in parsed_jd['required_skills']:
            if s in cand_skill_names:
                req_matched_list.append(s)
        
        req_ratio = len(req_matched_list) / len(parsed_jd['required_skills']) if parsed_jd['required_skills'] else 1.0
        
        pref_matched_count = sum(1 for s in parsed_jd['preferred_skills'] if s in cand_skill_names)
        pref_ratio = pref_matched_count / len(parsed_jd['preferred_skills']) if parsed_jd['preferred_skills'] else 1.0
        
        skill_score = 0.8 * req_ratio + 0.2 * pref_ratio
        
        # 3. Career Relevance Score with Semantic IR/Recommendation Boost
        # We explicitly search for conceptual search/recommendation engineering keywords (plain-language Tier 5)
        history_desc_combined = " ".join([h.get('description', '') for h in history if h.get('description')]).lower()
        history_titles_combined = " ".join([h.get('title', '') for h in history if h.get('title')]).lower()
        
        jd_search_keywords = ["search", "retrieval", "ranking", "recommendation", "recommender", "collaborative filtering", "personalization", "relevance"]
        search_matches = sum(1 for kw in jd_search_keywords if kw in history_desc_combined or kw in history_titles_combined)
        
        # Check CV/Speech/Robotics expertise (Disliked in JD)
        disliked_keywords = ["computer vision", "image classification", "object detection", "speech recognition", "tts", "robotics"]
        disliked_matches = sum(1 for kw in disliked_keywords if kw in history_desc_combined or kw in history_titles_combined)
        
        # Base relevance: ratio of required skills matched in history descriptions
        skills_in_history_desc = sum(1 for s in parsed_jd['required_skills'] if s in history_desc_combined)
        desc_ratio = skills_in_history_desc / len(parsed_jd['required_skills']) if parsed_jd['required_skills'] else 1.0
        
        title_words = ["engineer", "developer", "scientist", "programmer", "specialist"]
        has_prod_title = any(tw in history_titles_combined for tw in title_words)
        title_score = 1.0 if has_prod_title else 0.0
        
        base_relevance = 0.7 * desc_ratio + 0.3 * title_score
        
        # Boost for semantic search/recommendation and penalize pure CV/Speech
        relevance_score = base_relevance
        if search_matches > 0:
            relevance_score = min(1.0, relevance_score + 0.15 * search_matches)
        if disliked_matches > 0 and search_matches == 0:
            # Penalize pure CV/Speech candidates who don't show search/recs experience
            relevance_score = max(0.0, relevance_score - 0.25)
            
        # 4. Product Company Score
        product_months = sum(h.get('duration_months', 0) for h in history if h.get('industry') in PRODUCT_INDUSTRIES)
        total_months = sum(h.get('duration_months', 0) for h in history)
        product_score = product_months / total_months if total_months > 0 else 0.0
        
        # 5. Stability Score (avg tenure)
        avg_tenure = total_months / len(history) if history else 0.0
        if avg_tenure >= 24.0:
            stability_score = 1.0
        else:
            stability_score = avg_tenure / 24.0
            if avg_tenure < 12.0:
                stability_score *= 0.5
                
        # 6. Behavioral Score (Engagement, Response rate, notice period, location)
        github = signals.get('github_activity_score', -1)
        github_score = max(0.0, github) / 100.0
        response_rate = signals.get('recruiter_response_rate', 0.0)
        open_to_work = 1.0 if signals.get('open_to_work_flag') else 0.0
        
        active_date_str = signals.get('last_active_date')
        activity_score = 0.0
        if active_date_str:
            try:
                active_date = datetime.strptime(active_date_str, "%Y-%m-%d")
                days_inactive = (ref_date - active_date).days
                activity_score = max(0.0, 1.0 - days_inactive / 180.0)
            except:
                pass
                
        # Notice Period scoring: sub-30 days gets 1.0, 30-60 gets 0.6, 60-90 gets 0.3, >90 gets 0.0
        notice = signals.get('notice_period_days', 0)
        if notice <= 30:
            notice_score = 1.0
        elif notice <= 60:
            notice_score = 0.6
        elif notice <= 90:
            notice_score = 0.3
        else:
            notice_score = 0.0
            
        behavioral_score = (
            0.3 * response_rate + 
            0.2 * open_to_work + 
            0.2 * activity_score + 
            0.15 * github_score + 
            0.15 * notice_score
        )
        
        # Location modifier: high score if in India (Noida/Pune/Mumbai/Hyderabad/Delhi NCR)
        # Outside India gets penalized (no visa sponsorship)
        loc = prof.get('location', '').lower()
        country = prof.get('country', '').lower()
        location_penalty = 0.0
        
        if country != "india":
            # outside India: apply heavy visa penalty
            location_penalty = 0.15
        elif any(city.lower() in loc for city in ["noida", "pune", "mumbai", "hyderabad", "delhi"]):
            # inside preferred cities: add small behavioral bonus
            behavioral_score = min(1.0, behavioral_score + 0.05)
            
        # 7. Education Tier Score
        tier_weights = {'tier_1': 1.0, 'tier_2': 0.7, 'tier_3': 0.4, 'tier_4': 0.1}
        edu_score = 0.0
        if edu:
            edu_score = max(tier_weights.get(e.get('tier'), 0.0) for e in edu)
            
        # 8. Compute final weighted sum
        final_score = (
            w_dense * dense_norm +
            w_bm25 * bm25_norm +
            w_skills * skill_score +
            w_relevance * relevance_score +
            w_product * product_score +
            w_stability * stability_score +
            w_behavioral * behavioral_score +
            w_education * edu_score
        )
        
        # 9. Soft penalties: contact details verification and visa sponsorship
        contact_penalty = 0.0
        if not signals.get('verified_email'):
            contact_penalty += 0.05
        if not signals.get('verified_phone'):
            contact_penalty += 0.05
            
        final_score = max(0.0, final_score - contact_penalty - location_penalty)
        
        scored_candidates.append({
            "candidate": cand,
            "line_index": c['line_index'],
            "score": final_score,
            "beh_score": behavioral_score,
            "matched_req_skills": req_matched_list
        })

    # -------------------------------------------------------------
    # Step 6: Rank Top 100 & Deterministic Tiebreaking
    # -------------------------------------------------------------
    print("\n--- Step 6: Sorting & Selecting Top 100 ---")
    scored_candidates.sort(key=lambda x: (-round(x['score'], 4), x['candidate']['candidate_id']))
    
    top_100 = scored_candidates[:100]
    print(f"Selected top {len(top_100)} candidates.")

    # -------------------------------------------------------------
    # Step 7: Generate Reasoning
    # -------------------------------------------------------------
    print("\n--- Step 7: Generating Fact-Based Reasonings ---")
    submission_rows = []
    
    for rank_idx, sc in enumerate(top_100):
        rank = rank_idx + 1
        cand = sc['candidate']
        cid = cand['candidate_id']
        score = sc['score']
        
        reasoning = generate_candidate_reasoning(
            cand=cand, 
            rank=rank, 
            score=score, 
            jd_required_skills=parsed_jd['required_skills'], 
            matched_req_skills=sc['matched_req_skills']
        )
        
        submission_rows.append({
            "candidate_id": cid,
            "rank": rank,
            "score": round(score, 4),
            "reasoning": reasoning
        })

    # -------------------------------------------------------------
    # Step 8: Output to CSV
    # -------------------------------------------------------------
    print(f"\n--- Step 8: Writing Output CSV: {args.out} ---")
    fieldnames = ["candidate_id", "rank", "score", "reasoning"]
    try:
        with open(args.out, 'w', encoding='utf-8', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            for row in submission_rows:
                writer.writerow(row)
    except PermissionError:
        import time
        fallback_name = args.out.replace(".csv", f"_fallback_{int(time.time())}.csv")
        print(f"WARNING: Permission denied to write to {args.out}. It might be open in Excel.")
        print(f"Writing to fallback file: {fallback_name}")
        with open(fallback_name, 'w', encoding='utf-8', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            for row in submission_rows:
                writer.writerow(row)
            
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    print(f"\nPipeline successfully completed in {duration:.2f} seconds!")
    print(f"Top 5 candidates preview:")
    for row in submission_rows[:5]:
        print(f"  Rank {row['rank']}: ID={row['candidate_id']}, Score={row['score']}, Reasoning={row['reasoning']}")


if __name__ == "__main__":
    main()
