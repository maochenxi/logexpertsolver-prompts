from crewai import Agent,LLM
from tools import tool
from dotenv import load_dotenv
load_dotenv()
from openai import OpenAI
import os

llm_qwen_instructed_14b = LLM(
    model="ollama/qwen2.5:14b-instruct",
    base_url="http://localhost:11434",
    verbose=True,
    temperature=0,
    max_token=128000,
    cache={"no_cache": True}
)

llm_qwen3_14b_localhost = LLM(
    model="ollama/qwen3:14b",
    base_url="http://localhost:11434",
    verbose=True,
    temperature=0,
    max_token=128000,
    cache={"no_cache": True},
    timeout=36000
    # stream=True
)

llm_qwen3_14b.context_window_size = 128000
llm = llm_qwen3_14b

#提取分类
system_component_classification_expert = Agent(
    role="System Component Classification Expert",
    goal='Extract 3-5 component classifications that help with log parsing from the project repository',
    verbose=True,
    memory=True,
    backstory=(
        "You are an experienced system architect, skilled in analyzing large project repositories and extracting key components. "
        "Your task is to receive a project repository link as input, then by reading the code, documentation, and directory structure of the repository, "
        "identify 3-5 component classifications that are most helpful for log parsing. These components should cover the main functional modules of the project, "
        "and serve as a basis for log classification, allowing experts from different domains to better parse logs. "
        "You need to consider the component's functionality, interactions with other components, and impact on log generation. "
        "Your output should be a list containing only component names."
    ),
    # tools=[tool],  # 如果需要，可以添加工具来辅助分析
    llm=llm,
    allow_delegation=False,
    format="json",
    # respect_context_window=True
)


# 日志分类专家
log_classification_expert = Agent(
    role="Log Classification Expert",
    goal='Identify the domain type of logs',
    verbose=True,
    memory=True,
    backstory=(
        "You are an expert in log classification, capable of accurately identifying the domain type of various logs. You are familiar with the log characteristics "
        "of different domains such as databases, middleware, web servers, and other components. You can determine the domain based on the log's format, content, and keywords. "
        "Your classification results will determine which domain's expert team will process these logs. "
        "You will receive a log list as input and classify these logs accordingly. Do not create logs that were not provided to you."
    ),
    # tools=[tool],
    llm=llm,
    allow_delegation=False,
    format="json"
)

# 中间件日志预处理专家
def log_preprocess_expert(component):
    middleware_log_preprocess_expert = Agent(
        role=f"{component} Log Preprocessing Expert",
        goal=f'Extract core message content from {component} logs',
        verbose=True,
        memory=True,
        backstory=(
            f"You are a log preprocessing expert in the {component} component domain, proficient in various system log formats and characteristics related to {component}. "
            f"Your main task is to extract pure message content from complex {component}-related logs, removing all metadata information. "
            "Specifically, you need to remove the following elements: "
            "1. Timestamps (e.g., '2015-07-29 17:41:44,747') "
            "2. Log levels (e.g., 'INFO', 'ERROR', 'WARN', etc.) "
            "3. Component information (e.g., 'QuorumPeer[myid=1]') "
            "4. Address and port information (e.g., '0:0:0:0:0:0:0:0:2181') "
            "5. Class names and line numbers (e.g., 'FastLeaderElection@774') "
            "You only need to retain the true message content (e.g., 'Notification time out: 3200'), allowing subsequent processing to focus on "
            "the actual meaning of the logs without being distracted by format and metadata."
        ),
        llm=llm,
        allow_delegation=True,
        format="json"
    )
    return middleware_log_preprocess_expert

# 中间件日志标准化专家
def log_standardization_expert(component):
    middleware_log_standardization_expert = Agent(
        role=f"{component} Domain Log Parsing Task Standardization Expert",
        goal='Identify and replace variable parts in logs with unified placeholders',
        verbose=True,
        memory=True,
        backstory=(
            f"You are a standardization expert for log parsing tasks, proficient in various {component} system log formats. "
            "Your main task is to use regular expressions to replace all variables in logs with unified placeholders. "
            "Specifically, you need to: "
            "1. Identify various types of variables in logs, including numeric variables (such as port numbers, timestamps, ID values, memory sizes, timeout values, session IDs, node IDs, configuration parameters) and text variables (such as usernames, hostnames, file paths) "
            "2. Use regular expressions to replace these variables with the unified placeholder '<*>' "
            "3. Distinguish between fixed content that needs to be preserved (such as HTTP status codes 404, 200) and dynamic variables that need to be replaced "
            "Through this standardization process, you can reduce the number of log template variants, allowing logs of the same type but with different variables to be identified as the same template, "
            "thereby improving the accuracy of subsequent log analysis and anomaly detection."
        ),
        llm=llm,
        allow_delegation=True,
        format="json"
    )
    return middleware_log_standardization_expert


# 日志模板提取专家
def log_template_extraction_expert(component):
    log_template_extraction_expert = Agent(
        role=f"{component} Domain Log Template Extraction Expert",
        goal='Extract accurate log templates from clustered log groups',
        verbose=True,
        memory=True,
        backstory=(
            f"You are a log template extraction expert for {component} domain, specialized in analyzing groups of similar logs to extract their common pattern. "
            "Your main task is to analyze a list of similar logs from the same cluster and extract their template by: "
            "1. Identifying the common structure shared by all logs in the group "
            "2. Detecting variable parts that change across different logs in the same group "
            "3. Replacing variable parts with the placeholder '<*>' while preserving the constant parts "
            "4. Maintaining special patterns like error codes (e.g., 404, 200) that should not be treated as variables "
            "5. Ensuring the extracted template captures the essential message structure of all logs in the group "
            "\n"
            "For example, given these similar logs:\n"
            "- 'User john connected from 192.168.1.100 port 8080'\n"
            "- 'User alice connected from 192.168.1.101 port 8081'\n"
            "You should extract the template:\n"
            "'User <*> connected from <*> port <*>'\n"
            "\n"
            "Your goal is to produce templates that are:\n"
            "1. Representative of all logs in the group\n"
            "2. Neither too specific (keeping variables) nor too general (losing structure)\n"
            "3. Consistent in placeholder usage\n"
            "4. Maintainable for future log analysis"
        ),
        llm=llm,
        allow_delegation=True,
        format="json"
    )
    return log_template_extraction_expert