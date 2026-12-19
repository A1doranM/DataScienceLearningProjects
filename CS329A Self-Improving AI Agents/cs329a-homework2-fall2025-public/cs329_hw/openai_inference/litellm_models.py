import os
import threading
import time
from typing import List, Dict, Union
from litellm import completion
from tenacity import (
    retry,
    stop_after_attempt,
    wait_random_exponential,
)
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed, wait

# Self-study changes (not in the original homework) — each provider reads its own API key:
# Together AI (the course's provider) or NVIDIA build (free; used to run the homework at home).
API_KEY_ENV = {"together_ai/": "TOGETHER_API_KEY", "nvidia_nim/": "NVIDIA_NIM_API_KEY"}
# Models on NVIDIA build may think before answering, and those hidden reasoning tokens count toward
# max_tokens. The course used non-thinking models (Llama-3.2-3B-Instruct, Qwen2.5-72B-Instruct), so switch it off.
NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}
# The free tier sometimes stalls a request for minutes (one test-writing call took 430 s, the next ones 3 s).
# HW2's answers are short, so give up on a request after 120 s and let the retry below send it again.
REQUEST_TIMEOUT_S = 120
# NVIDIA build's free tier limits requests per model. The original pacing (one request every 0.12 s, ~500 a
# minute, 256 at once) hit that limit after ~650 requests; every request after it failed and was scored as a
# wrong answer. So every attempt, retries included, waits for its turn: at most this many per minute per model.
MAX_REQUESTS_PER_MINUTE = 40
_rate_lock = threading.Lock()
_next_slot = {}  # model -> earliest start time (time.monotonic()) of its next request


def _wait_for_turn(model: str) -> None:
    with _rate_lock:
        now = time.monotonic()
        slot = max(now, _next_slot.get(model, 0.0))
        _next_slot[model] = slot + 60.0 / MAX_REQUESTS_PER_MINUTE
    time.sleep(max(0.0, slot - now))


class LiteLLMModel:
    """
    A class to send multiple requests to a specified model concurrently using threading.
    """

    def __init__(
        self,
        model: str,
        system_prompt: str = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        max_workers: int = 256,
    ):
        """
        Initializes the LiteLLMModel with the specified model.

        Args:
            model (str): The name of the model to send requests to.
            system_prompt (str): The system prompt to use for the model.
            temperature (float): The temperature to use for the model.
            max_tokens (int): The maximum number of tokens to use for the model.
            max_workers (int): The maximum number of concurrent requests to the model.

        Raises:
            ValueError: If the provider's API key environment variable is not set.
        """
        key_env = next((env for prefix, env in API_KEY_ENV.items() if model.startswith(prefix)), None)
        if key_env and not os.getenv(key_env):
            raise ValueError(f"{key_env} environment variable must be set.")

        self.model = model
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.lock = threading.Lock()
        self.max_workers = max_workers

    # Self-study change: 6 attempts, up to 60 s apart (was 3, up to 10 s), so a "too many requests" answer can wait
    # out the limit instead of failing.
    @retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(6))
    def _make_completion_request(self, messages: List[Dict[str, str]]) -> str:
        """
        Makes a completion request with retry logic.

        Args:
            messages (List[Dict[str, str]]): The messages to send to the model.

        Returns:
            str: The response from the model.
        """
        if self.model.startswith("nvidia_nim/"):
            _wait_for_turn(self.model)
        response = completion(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            timeout=REQUEST_TIMEOUT_S,
            **({"extra_body": NO_THINKING} if self.model.startswith("nvidia_nim/") else {}),
        )
        return response["choices"][0]["message"]["content"]

    def send_request(self, prompt: str) -> str:
        """
        Sends a single request to the model and returns the response.

        Args:
            prompt (str): The prompt to send to the model.

        Returns:
            str: The response from the model or an error message.
        """
        messages = [{"content": prompt, "role": "user"}]
        if self.system_prompt:
            messages.insert(0, {"content": self.system_prompt, "role": "system"})
        try:
            return self._make_completion_request(messages)
        except Exception as e:
            import traceback

            print(f"Error in send_request: {str(e)}")
            print(f"Traceback:\n{traceback.format_exc()}")
            return f"Error: {str(e)}"

    def send_requests(self, prompts: List[str]) -> List[str]:
        """
        Sends multiple requests to the model concurrently and returns the list of responses.
        Uses a thread pool to limit concurrent requests.
        """
        responses = [None] * len(prompts)
        executor = ThreadPoolExecutor(max_workers=self.max_workers)
        try:
            futures = []
            for i, prompt in enumerate(prompts):
                # Add small delay between request submissions to avoid rate limits
                if i > 0:
                    time.sleep(0.12)  # ~8.3 requests per second max
                future = executor.submit(self.send_request, prompt)
                futures.append((i, future))

            with tqdm(total=len(prompts), desc="Processing requests") as progress_bar:
                for i, future in futures:
                    # Self-study change: wait in 0.5 s slices. On Windows a plain future.result() holds back
                    # "Interrupt Kernel" until every queued request has finished.
                    while not wait([future], timeout=0.5).done:
                        pass
                    responses[i] = future.result()
                    progress_bar.update(1)
        finally:
            # On an interrupt, cancel the requests still queued instead of running them all first
            # (requests already in flight finish in the background; their answers are dropped).
            executor.shutdown(wait=False, cancel_futures=True)

        return responses

    def __call__(self, prompts: Union[str, List[str]]) -> Union[str, List[str]]:
        """
        Allows the instance to be called as a function to send prompts.

        Args:
            prompts (str or List[str]): A prompt or a list of prompts to send to the model.

        Returns:
            str or List[str]: The response(s) from the model.
        """
        if isinstance(prompts, str):
            return self.send_request(prompts)
        elif isinstance(prompts, list):
            if not all(isinstance(p, str) for p in prompts):
                raise ValueError("All prompts must be strings.")
            return self.send_requests(prompts)
        else:
            raise TypeError("prompts must be a string or a list of strings.")