import streamlit as st
import requests
from typing import List, Dict, Optional

# ===================== 从 Secrets 读取配置 =====================
# 文本模型通用 base_url（ChatGPT 和 Gemini 使用此代理）
BASE_URL = st.secrets.get("BASE_URL", "https://api.apiyi.com/v1")

# ChatGPT 配置
CHATGPT_API_KEY = st.secrets["CHATGPT_API_KEY"]
CHATGPT_MODEL = st.secrets.get("CHATGPT_MODEL", "gpt-5-mini")

# Gemini 配置
GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
GEMINI_MODEL = st.secrets.get("GEMINI_MODEL", "gemini-3-flash-preview")

# DeepSeek 配置（官方 API）
DEEPSEEK_API_KEY = st.secrets["DEEPSEEK_API_KEY"]
DEEPSEEK_BASE_URL = st.secrets.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
DEEPSEEK_MODEL = st.secrets.get("DEEPSEEK_MODEL", "deepseek-chat")

# 图像生成配置（硅基流动 SiliconFlow）
IMAGE_API_KEY = st.secrets["IMAGE_API_KEY"]
IMAGE_API_URL = st.secrets.get("IMAGE_API_URL", "https://api.siliconflow.cn/v1/images/generations")
IMAGE_MODEL = st.secrets.get("IMAGE_MODEL", "Kwai-Kolors/Kolors")
# 图片生成可选参数（可保留默认值，也可让用户调整，这里使用固定合理值）
IMAGE_SIZE = st.secrets.get("IMAGE_SIZE", "1024x1024")
BATCH_SIZE = int(st.secrets.get("BATCH_SIZE", "1"))
NUM_INFERENCE_STEPS = int(st.secrets.get("NUM_INFERENCE_STEPS", "20"))
GUIDANCE_SCALE = float(st.secrets.get("GUIDANCE_SCALE", "7.5"))


# ===================== 文本模型调用类（兼容 OpenAI 格式）=====================
class TextChat:
    def __init__(self, api_key: str, model: str, base_url: str):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip('/')
        self.conversation_history: List[Dict[str, str]] = []

    def _call_api(self, messages: List[Dict[str, str]]) -> Optional[str]:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False
        }
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=60)
            resp.raise_for_status()
            data = resp.json()
            if "choices" in data and len(data["choices"]) > 0:
                return data["choices"][0]["message"]["content"]
            else:
                st.error(f"响应格式异常: {data}")
                return None
        except Exception as e:
            st.error(f"API 请求失败: {e}")
            return None

    def send_message(self, user_input: str) -> Optional[str]:
        self.conversation_history.append({"role": "user", "content": user_input})
        reply = self._call_api(self.conversation_history)
        if reply:
            self.conversation_history.append({"role": "assistant", "content": reply})
        return reply

    def clear_history(self):
        self.conversation_history = []

    def get_history(self):
        return self.conversation_history.copy()


# ===================== 图像生成函数（适配硅基流动 Kwai-Kolors/Kolors）=====================
def generate_image(prompt: str) -> Optional[str]:
    """调用 SiliconFlow 生成图片，返回图片 URL"""
    headers = {
        "Authorization": f"Bearer {IMAGE_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": IMAGE_MODEL,
        "prompt": prompt,
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "num_inference_steps": NUM_INFERENCE_STEPS,
        "guidance_scale": GUIDANCE_SCALE
    }
    try:
        resp = requests.post(IMAGE_API_URL, headers=headers, json=payload, timeout=90)
        resp.raise_for_status()
        data = resp.json()
        # 硅基流动返回格式：{"data":[{"url":"..."}]}
        if "data" in data and len(data["data"]) > 0 and "url" in data["data"][0]:
            return data["data"][0]["url"]
        else:
            st.error(f"图片生成响应异常: {data}")
            return None
    except Exception as e:
        st.error(f"图片生成失败: {e}")
        return None


# ===================== Streamlit UI =====================
st.set_page_config(page_title=" AI 助手", page_icon="🎨", layout="centered")

st.title("🤖 AI 助手")
st.caption("ChatGPT · Gemini · DeepSeek · 图片生成（Kwai-Kolors）")

# ------------------- 侧边栏：模型选择 + 控制 -------------------
with st.sidebar:
    st.header("⚙️ 控制面板")
    model_option = st.radio(
        "选择功能",
        ["💬 ChatGPT", "💬 Gemini", "💬 DeepSeek", "🎨 图片生成"],
        index=0,
        help="切换功能时，对话历史会自动保留（图片生成无历史）"
    )

    if st.button("🧹 清空当前对话/记录"):
        if model_option != "🎨 图片生成":
            current_key = model_option.replace("💬 ", "")
            if current_key in st.session_state.text_chats:
                st.session_state.text_chats[current_key].clear_history()
            st.session_state.messages = []
        else:
            st.session_state.messages = []
        st.rerun()

    # 显示当前图片生成参数（只读，方便调试）
    if model_option == "🎨 图片生成":
        st.divider()
        st.caption(f"📐 图片尺寸: {IMAGE_SIZE}")
        st.caption(f"🔄 推理步数: {NUM_INFERENCE_STEPS}")
        st.caption(f"🎚️ 引导尺度: {GUIDANCE_SCALE}")

# ------------------- 初始化 session_state -------------------
if "text_chats" not in st.session_state:
    st.session_state.text_chats = {
        "ChatGPT": TextChat(CHATGPT_API_KEY, CHATGPT_MODEL, BASE_URL),
        "Gemini": TextChat(GEMINI_API_KEY, GEMINI_MODEL, BASE_URL),
        "DeepSeek": TextChat(DEEPSEEK_API_KEY, DEEPSEEK_MODEL, DEEPSEEK_BASE_URL),
    }

if "messages" not in st.session_state:
    st.session_state.messages = []
if "current_mode" not in st.session_state:
    st.session_state.current_mode = "ChatGPT"

# 模式切换时，加载对应模式的历史消息
def switch_mode(new_mode):
    if new_mode == st.session_state.current_mode:
        return
    st.session_state.current_mode = new_mode
    if new_mode != "🎨 图片生成":
        chat_obj = st.session_state.text_chats[new_mode]
        hist = chat_obj.get_history()
        new_msgs = []
        for msg in hist:
            new_msgs.append({"role": msg["role"], "content": msg["content"]})
        st.session_state.messages = new_msgs
    else:
        st.session_state.messages = []

current_mode_display = {
    "💬 ChatGPT": "ChatGPT",
    "💬 Gemini": "Gemini",
    "💬 DeepSeek": "DeepSeek",
    "🎨 图片生成": "🎨 图片生成"
}[model_option]

if st.session_state.current_mode != current_mode_display:
    switch_mode(current_mode_display)

# ------------------- 显示聊天/图片记录 -------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and msg["content"].startswith("![image]("):
            url = msg["content"][9:-2]
            st.image(url, use_column_width=True)
        else:
            st.markdown(msg["content"])

# ------------------- 输入处理 -------------------
if st.session_state.current_mode == "🎨 图片生成":
    prompt = st.chat_input("描述你想生成的图片...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("🎨 正在生成图片，请稍等..."):
                img_url = generate_image(prompt)
                if img_url:
                    st.image(img_url, use_column_width=True)
                    st.session_state.messages.append({"role": "assistant", "content": f"![image]({img_url})"})
                else:
                    st.error("图片生成失败，请检查配置或稍后重试")
                    st.session_state.messages.append({"role": "assistant", "content": "图片生成失败"})
else:
    prompt = st.chat_input("输入你的问题...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        current_model_name = st.session_state.current_mode
        chat_instance = st.session_state.text_chats[current_model_name]
        with st.chat_message("assistant"):
            with st.spinner(f"{current_model_name} 思考中..."):
                reply = chat_instance.send_message(prompt)
            if reply:
                st.markdown(reply)
                st.session_state.messages.append({"role": "assistant", "content": reply})
            else:
                st.error("未收到回复，请检查 API 配置")
                st.session_state.messages.append({"role": "assistant", "content": "[出错] 未收到有效回复"})