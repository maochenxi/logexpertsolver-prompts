from crewai import Task, Crew, Process
from tools import tool
from agents import (
    log_classification_expert,
    log_preprocess_expert,
    log_standardization_expert,
    log_template_extraction_expert,
    system_component_classification_expert
)
import os
import json
import re
import csv
from datetime import datetime
from pydantic import BaseModel

task_component_classification_task = Task(
    description=(
        "You are a system architect. Your task is to analyze the given project repository and extract 3-5 component classifications that are most helpful for log parsing. "
        "You need to carefully read the code, documentation, and directory structure of the repository to understand the functional modules and relationships between components. "
        "You need to consider the following aspects: "
        "1. Component functionality: What core functions does this component handle? What role does it play in the entire system? "
        "2. Interaction with other components: Which other components does it interact with? How are these interactions implemented? "
        "3. Impact on log generation: What types of logs does this component generate during runtime? What information do these logs contain? "
        "You need to select components that cover the main functional modules of the project and can serve as a basis for log classification. "
        "For example, if the project includes a component responsible for handling user requests, this component might be a good choice. "
        "You need to output a list containing component names and brief descriptions. The descriptions should be clear and understandable to other experts. "
        "Please note that your goal is to provide a foundation for subsequent log parsing work, so the selected components should help experts better understand the meaning of logs. "
        "/no-think."
        "Project name: {project}, "
        "Project directory structure and description: {project_structure}"
    ),
    agent=system_component_classification_expert,
    expected_output="A list containing English component names, such as '['component 1','component 2']'."
)

# Define the Pydantic model for the blog
class Blog(BaseModel):
    index: int
    domain: str
    log: str
class BlogList(BaseModel):
    logs: list[Blog]

# 日志分类任务
log_classification_task = Task(
    description=(
        "Analyze this newline-separated log list {raw_logs}, and classify each log into one of the following domains: {classification_list}. "
        "1. You need to determine the domain based on the log's format, content, and characteristics. "
        "2. Each log must be assigned to a domain, even if not 100% certain. "
        "3. If a log could belong to multiple domains, choose only the most likely one. "
        "4. The classified content should be a JSON containing 5 log entries. "
        "5. Each log dictionary should contain the following fields: index (the log's position in the original list), domain (the classified domain), and log (the corresponding log content). "
        "6. The JSON must contain all 5 original logs, maintaining their original sequence order. Do not swap logs or delete any logs. "
        "Please note, if 5 logs are sent to you, you must return these 5 logs classified, without changing their order or modifying their content. "
        "Please note, only return the JSON content, no additional text explanation."
        "/no-think."
    ),
    expected_output=(
        "Return a JSON with logs in the same order as input, each log containing: index (0-4), domain (classified domain), and log (log content). Return only the JSON, no additional text."
    ),
    agent=log_classification_expert,
    output_json=BlogList
)

# 中间件日志预处理任务
def log_preprocess_task(component):
    agent = log_preprocess_expert(component)
    middleware_log_preprocess_task = Task(
        description=(
            f"Preprocess the received {component} logs "
            "'{middleware_logs}' to extract core message content. "
            "You need to remove the following elements: "
            "1. Timestamps, such as '2015-07-29 17:41:44,747'. "
            "2. Log levels, such as 'INFO', 'ERROR', 'WARN', '[notice]', 'FATAL', 'RAS KERNEL INFO'. "
            "3. Component information, such as 'QuorumPeer[myid=1]'. "
            "4. Address and port information, such as '0:0:0:0:0:0:0:0:2181'. "
            "5. Class names and line numbers, such as 'FastLeaderElection@774'. "
            "6. You need to remove timestamps, log levels, component information, etc., keeping only the true message content, including numeric variables and ',' '/' punctuation. "
            "7. Return one preprocessed log message content. "
            "8. The extracted message must be a continuous substring of the original log, not a reconstructed message."
            "Please note, preserve the complete log message, do not delete any content, and the processed log content should be a coherent statement in the original log."
            "/no-think "
            # "/think,Please think first, then output in the following format: Thought: [summarize your thinking], Action: [the action to be performed], Action Input: [the input parameters for the action]."
            # "<thoughts> Complete reasoning in at most 2 steps. Step 1: Analyze the log structure and characteristics. Step 2: Determine and apply standardization methods. </thoughts>"
        ),
        expected_output=(
            "Return a string representing the preprocessed log message. "
            "Please respond in English."
        ),
        agent=agent,
        format="json"
    )
    return middleware_log_preprocess_task

# 中间件日志标准化任务
def log_standardization_task(component):
    agent = log_standardization_expert(component)
    middleware_log_standardization_task = Task(
        description=(
            f"Perform standardization processing on the preprocessed {component} log parsing task. You need to analyze this log enclosed in single quotes, identify constant and variable parts, and replace all numeric variables with the unified placeholder '<*>'. "
            "You need to: "
            "1. Identify all numbers in the log (such as IP addresses, port numbers, ID values, memory sizes, timeout values, session IDs, server IDs, channel IDs, etc.). For example, IP address format '/127.0.0.1:8080' will be replaced with '/<*>:<*>', port numbers must be kept as complete placeholders, IP addresses and port numbers should be expressed as two separate placeholders separated by ':'. "
            "2. Replace all numbers with the unified placeholder '<*>', the placeholder must be complete '<*>'. "
            "3. For logs without numbers, return the log itself. "
            "4. Numbers need to be replaced as a whole with '<*>', even if at the beginning or meaningless numbers. "
            "5. IP addresses should be replaced as a whole with a complete placeholder, for example '127.0.0.1' becomes '<*>'. "
            "6. Numbers after '=' are generally replaced with placeholders. "
            "7. Date + time are generally treated as a whole numeric variable and replaced with a placeholder. "
            "8. If a message starts or ends with a number, it should also be replaced with the placeholder '<*>'. "
            "9. Decimal numbers should be treated as a whole and replaced with a single placeholder '<*>'."
            "10. The standardized log message must be a continuous part of the original log. Do not rearrange, add, or remove words that change the original log structure."
            "11. Do NOT replace directory paths with placeholders, keep them as is, even if they contain numbers."
            "12. Negative numbers (like -1, -2.5) should be treated as a whole and replaced with a single placeholder '<*>'."
            "13. For special characters followed by numbers (like #1, @2, $3), replace only the number part with a placeholder, keeping the special character."
            # "/think,Please think first, then output in the following format: Thought: [summarize your thinking], Action: [the action to be performed], Action Input: [the input parameters for the action]."
            "/no-think "
            # "<thoughts> Complete reasoning in at most 2 steps. Step 1: Analyze the log structure and characteristics. Step 2: Determine and apply standardization methods. </thoughts>"
            "The input log is: {preprocessed_logs}"
        ),
        expected_output=(
            "Return only the standardized log message, no additional explanation. "
            "Please respond in English."
        ),
        agent=agent,
        format="json"
    )
    return middleware_log_standardization_task


# 中间件日志文本变量标准化任务
def log_text_standardization_task(component):
    agent = log_standardization_expert(component)
    middleware_log_text_standardization_task = Task(
        description=(
            f"Complete the log parsing task, perform text variable standardization on middleware logs where numeric variables have been standardized. You need to analyze this {component} log, identify text variables, and replace these text variables with the unified placeholder '<*>'. "
            "You need to: "
            "1. Identify text variables in the log (such as usernames, hostnames, file paths, error messages, etc.). "
            "2. All file paths and directories should be replaced as a whole with a single placeholder '<*>'. For example, paths like '/var/log/app.log' should be replaced with just one '<*>' for the entire path. "
            "3. All API request paths should also be replaced as a whole with a single placeholder '<*>', regardless of their length. "
            "4. Replace these text variables with the unified complete placeholder '<*>', do not change the log structure and content. "
            "5. Do not modify existing '<*>' placeholders, these are numeric variables replaced in previous steps. "
            "6. For short logs with only one word, keep them as is, do not perform variable replacement, such as 'FOLLOWING'. "
            "7. The placeholder must be the complete '<*>' symbol. "
            "8. Please preserve the complete '/IP:port' structure, for example '/<*>:<*>'. "
            "9. Text variables after '=' are generally replaced with placeholders. "
            "10. Block identifiers like 'blk_1234' are replaced with placeholder '<*>'. "
            "11. Website and identifier forms are replaced as a whole with placeholder '<*>'. "
            "12. Do not replace the entire log with a placeholder. Only replace specific text variables while maintaining the overall log structure and meaning."
            "13. Preserve all punctuation marks, especially the ending period ('.') if it exists in the original log."
            "14. Be extremely conservative with replacements. Only replace text when it is clearly a variable entity (like a specific username, filepath, or hostname). Common words, technical terms, and general vocabulary should NOT be replaced."
            "15. When in doubt, DO NOT replace. It is better to keep the original text than to over-standardize with unnecessary replacements."
            "Please note, do not modify the original log structure. Try to minimize text variable replacements - only replace when absolutely necessary and when the text is clearly a variable entity. For example, words like 'stream', 'connection', 'server', 'client', etc., that are common technical terms should not be replaced with placeholders. "
            # "/think,Please think first, then output in the following format: Thought: [summarize your thinking], Action: [the action to be performed], Action Input: [the input parameters for the action]."
            "/no-think "
            # "<thoughts> Complete reasoning in at most 2 steps. Step 1: Analyze the log structure and characteristics. Step 2: Determine and apply standardization methods. </thoughts>"
            "The input log is: {numeric_standardized_logs}"
        ),
        expected_output=(
            "Return only the text variable standardized log message, no additional explanation, and do not arbitrarily modify log content. "
            "Please respond in English."
        ),
        agent=agent,
        format="json"
    )
    return middleware_log_text_standardization_task


# 日志模板提取任务
def log_template_extraction_task(component):
    agent = log_template_extraction_expert(component)
    log_template_extraction_task = Task(
        description=(
            f"Extract a common log template from a group of similar {component} domain logs that have been clustered together. "
            "Given a list of similar logs from the same cluster, you need to: "
            "1. Analyze all logs in the group to identify their common structure and pattern. "
            "2. Identify which parts are constant (appearing in all logs) and which parts are variables (changing across logs). "
            "3. Create a template by keeping constant parts unchanged and replacing variable parts with '<*>'. "
            "4. Follow these specific rules when creating templates: "
            "   - Replace all variable parts (numbers, IDs, timestamps, usernames, hostnames, etc.) with '<*>' "
            "   - Treat entire file paths as a single unit, replacing with one '<*>' (e.g., '/var/log/app.log' → '<*>') "
            "   - Treat API paths as a single unit (e.g., '/v2/servers/detail' → '<*>') "
            "   - Preserve IP:port structures as '/<*>:<*>' "
            "   - Replace variable identifiers like 'blk_1234' with '<*>' "
            "   - Keep common technical terms (e.g., 'connection', 'server', 'failed', 'error') unchanged "
            "   - Preserve all punctuation marks and log structure "
            "5. The template should be general enough to match all logs in the group but specific enough to maintain meaningful information. "
            "/no-think "
            "The input logs are: {logs}"
        ),
        expected_output=(
            "Return only the extracted template, no additional explanation. The template should capture the common pattern "
            "of all logs in the group while replacing variable parts with '<*>'. "
            "Please respond in English."
        ),
        agent=agent,
        format="json"
    )
    return log_template_extraction_task

# 辅助函数，用于从分类结果中提取领域及其对应的日志，并保存到单独的文件中
def extract_domains_and_save_logs(classification_result, component_classifications_list, logs, output_dir="./domain_logs"):
    # 创建输出目录（如果不存在）
    os.makedirs(output_dir, exist_ok=True)

    # 将 component_classifications_list 处理成 domain_logs 的形式
    domain_logs = {}
    for component in component_classifications_list:
        domain_logs[component] = {}

    print(f"转换后的 domain_logs: {domain_logs}")

    
    try:
        result_list = classification_result
        # 从结果中提取分类信息
        for item in result_list:
            index = str(item["index"])
            domain = item["domain"]
            domain_logs[domain][index] = item["log"]
    except Exception as e:
        print(f"解析分类结果时出错: {e}")
    
    # 保存各领域的日志到文件
    domain_files = {}
    for domain_key, domain_logs_dict in domain_logs.items():
        if domain_logs_dict:
            # 创建文件名
            file_name = f"{domain_key}.csv"
            file_path = os.path.join(output_dir, file_name)
            
            # 保存日志到文件
            with open(file_path, 'w', encoding='utf-8', newline='') as f:
                writer = csv.writer(f)  # 创建 csv.writer 对象
                writer.writerow(['id', 'log'])
                for id in domain_logs_dict.keys():
                    log = domain_logs_dict[id]
                    writer.writerow([id, log.strip()])
            print(f"已将{len(domain_logs_dict)}条{domain_key}领域的日志保存到文件: {file_path}")
            
            # 记录文件路径
            domain_files[domain_key] = file_path
    
    return domain_files

