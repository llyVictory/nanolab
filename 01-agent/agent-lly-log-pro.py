import json
import os
import subprocess
from flask.cli import load_dotenv
from openai import OpenAI
import logging


# 设置日志级别
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

log = logging.getLogger(__name__)

# 加载环境变量
load_dotenv()
# 查看是否成功加载了环境变量
from dotenv import dotenv_values
print(dotenv_values())

client = OpenAI(
    api_key=os.environ.get("OPENAI_API_KEY"),
    base_url=os.environ.get("OPENAI_BASE_URL")
)

log.info(f"OpenAI API Key: {os.environ.get('OPENAI_API_KEY')}")
log.info(f"OpenAI Base URL: {os.environ.get('OPENAI_BASE_URL')}")

# 定义参数
model = os.environ.get("OPENAI_MODEL")
log.info(f"Using OpenAI model: {model}")

# 定义工具
tools = [
    {
        "type": "function",
        "function": {
            "name": "execute_bash",
            "description": "Execute a bash command on the system",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                },
                "required": ["command"]
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read contents of a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                },
                "required": ["path"]
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write content to a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"]
            },
        },
    }

]

def execute_bash(command):
    try:
        result = subprocess.run(
            command, shell=True, capture_output=True, text=True,
            encoding="gbk", errors="replace", timeout=30,
        )
        return result.stdout + result.stderr
    except Exception as e:
        log.error(f"Error executing bash command: {e}")
        return str(e)

def read_file(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except Exception as e:
        log.error(f"Error reading file {path}: {e}")
        return str(e)


def write_file(path, content):
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Successfully wrote to {path}"
    except Exception as e:
        log.error(f"Error writing to file {path}: {e}")
        return str(e)


def parse_tool_arguments(raw_arguments):
    if not raw_arguments:
        return {}
    try:
        parsed = json.loads(raw_arguments)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError as error:
        return {"_arguments_parse_error": str(error)}

functions = {
    "execute_bash": execute_bash,
    "read_file": read_file,
    "write_file": write_file,
}




def run_agent(user_massage,max_iterations= 5):
    messages = [
        {"role": "system", "content": "You are a helpful assistant.Be concise."},
        {"role": "user", "content": user_massage}
    ]
    for _ in range(max_iterations):
        log.info(f"[Iteration {_+1}] Current messages: {messages}")
        # 调用模型
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools
        )
        # 获取模型响应message
        message =response.choices[0].message
        # 填充到上下文
        messages.append(message.model_dump())
        # 如果没有工具调用，说明模型已经给出了最终回答，直接返回
        if not message.tool_calls:
            return message.content

        # 遍历工具调用
        for tool_call in message.tool_calls:
            name = tool_call.function.name
            args = parse_tool_arguments(tool_call.function.arguments)
            log.info(f"[Tool] {name}({args})")
            #  如果参数解析错误，拿到错误原始信息
            if "_arguments_parse_error" in args:
                result = f"Error: {args['_arguments_parse_error']}"
            #  如果工具不存在，拿到不存在的工具名称
            elif name not in functions:
                result = f"Error: Unknown tool '{name}'"
            # 参数合法+工具存在
            else:
                # 执行工具函数
                try:
                    result = functions[name](**args)
                except Exception as e:
                    result = f"Error: {type(e).__name__}: {e}"
            # 将工具执行结果填充到上下文中
            messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": result})
    return "Max iterations reached"


if __name__ == "__main__":
    user_input = input("Enter your command: ")
    output = run_agent(user_input)
    print(f"Output:\n{output}")