package org.phonebuddy

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import android.view.View
import android.webkit.WebView
import android.webkit.WebViewClient
import org.json.JSONArray
import org.json.JSONObject
import org.json.JSONTokener
import java.nio.charset.StandardCharsets

interface EventListener {
    fun onEvent(eventJson: String)
}

interface GenerateTextListener {
    fun onComplete(envelopeJson: String)
}

interface HostToolListener {
    fun onHostToolRequest(callId: String, name: String, argumentsJson: String)
}

data class SessionMetadata(
    val id: String,
    val title: String,
    val createdAt: String = "",
    val updatedAt: String = "",
    val messageCount: Int = 0
)

data class StoredToolCall(
    val id: String,
    val name: String,
    val arguments: String
)

data class StoredChatMessage(
    val role: String,
    val content: String?,
    val reasoningContent: String?,
    val toolCalls: List<StoredToolCall> = emptyList(),
    val toolCallId: String? = null
)

data class StoredSessionData(
    val id: String,
    val title: String,
    val createdAt: String,
    val updatedAt: String,
    val messages: List<StoredChatMessage>
)

class NativeAgent : AutoCloseable {
    private var enginePtr: Long = 0
    @Volatile
    private var hostToolListener: HostToolListener? = null

    constructor(configJson: String, context: Context? = null) {
        enginePtr = nativeNewEngine(configJson)
        if (enginePtr != 0L) {
            activeAgents[enginePtr] = this
        }
        context?.let { enableSystemWebView(it) }
    }

    internal constructor(existingPtr: Long, context: Context? = null) {
        enginePtr = existingPtr
        if (enginePtr != 0L) {
            activeAgents[enginePtr] = this
        }
        context?.let { enableSystemWebView(it) }
    }

    fun chat(sessionId: String, userInput: String, listener: EventListener? = null): String? {
        check(enginePtr != 0L) { "Engine closed" }
        return nativeChat(enginePtr, sessionId, userInput, listener)
    }

    fun cancel(sessionId: String) {
        if (enginePtr != 0L) {
            nativeCancel(enginePtr, sessionId)
        }
    }

    fun getSession(sessionId: String): String? {
        check(enginePtr != 0L) { "Engine closed" }
        return nativeGetSession(enginePtr, sessionId)
    }

    fun getSessionData(sessionId: String): StoredSessionData? {
        val jsonStr = getSession(sessionId) ?: return null
        return try {
            val root = JSONObject(jsonStr)
            val id = root.optString("id", sessionId)
            val title = root.optString("title", "")
            val createdAt = root.optString("created_at", "")
            val updatedAt = root.optString("updated_at", "")
            val msgsArray = root.optJSONArray("items") ?: root.optJSONArray("messages") ?: JSONArray()
            val messages = mutableListOf<StoredChatMessage>()

            for (i in 0 until msgsArray.length()) {
                val m = msgsArray.getJSONObject(i)
                val itemType = m.optString("type", "")
                val role = when (itemType) {
                    "user" -> "user"
                    "assistant" -> "assistant"
                    "tool_result" -> "tool"
                    "system" -> "system"
                    "reasoning", "backend_tool_call" -> continue
                    else -> m.optString("role", "")
                }
                val content = if (m.has("content") && !m.isNull("content")) m.getString("content") else null
                val reasoning = if (m.has("reasoning_content") && !m.isNull("reasoning_content")) m.getString("reasoning_content") else null
                val toolCallId = if (m.has("tool_call_id") && !m.isNull("tool_call_id")) m.getString("tool_call_id") else null

                val toolCalls = mutableListOf<StoredToolCall>()
                val tcArray = m.optJSONArray("tool_calls")
                if (tcArray != null) {
                    for (j in 0 until tcArray.length()) {
                        val tc = tcArray.getJSONObject(j)
                        val tcId = tc.optString("id", "")
                        val fn = tc.optJSONObject("function")
                        val fnName = fn?.optString("name", "") ?: ""
                        val fnArgs = fn?.optString("arguments", "") ?: ""
                        toolCalls.add(StoredToolCall(tcId, fnName, fnArgs))
                    }
                }

                messages.add(
                    StoredChatMessage(
                        role = role,
                        content = content,
                        reasoningContent = reasoning,
                        toolCalls = toolCalls,
                        toolCallId = toolCallId
                    )
                )
            }

            StoredSessionData(
                id = id,
                title = title,
                createdAt = createdAt,
                updatedAt = updatedAt,
                messages = messages
            )
        } catch (_: Exception) {
            null
        }
    }

    fun listSessions(): String? {
        check(enginePtr != 0L) { "Engine closed" }
        return nativeListSessions(enginePtr)
    }

    fun listSessionItems(): List<SessionMetadata> {
        val jsonStr = listSessions() ?: return emptyList()
        return try {
            val array = JSONArray(jsonStr)
            val list = mutableListOf<SessionMetadata>()
            for (i in 0 until array.length()) {
                val item = array.getJSONObject(i)
                val id = item.optString("id", "")
                val title = item.optString("title", "")
                val createdAt = item.optString("created_at", "")
                val updatedAt = item.optString("updated_at", "")
                val messageCount = item.optInt("message_count", 0)
                if (id.isNotEmpty()) {
                    list.add(
                        SessionMetadata(
                            id = id,
                            title = title,
                            createdAt = createdAt,
                            updatedAt = updatedAt,
                            messageCount = messageCount
                        )
                    )
                }
            }
            list
        } catch (_: Exception) {
            emptyList()
        }
    }

    fun deleteSession(sessionId: String): Boolean {
        check(enginePtr != 0L) { "Engine closed" }
        return nativeDeleteSession(enginePtr, sessionId) == 0
    }

    /**
     * Register a hidden system WebView so `web_search` and `web_fetch` use Android's
     * system WebKit engine (supporting cookies, TLS, and JavaScript rendering).
     */
    fun enableSystemWebView(context: Context) {
        check(enginePtr != 0L) { "Engine closed" }
        SystemWebViewHost.install(this, context.applicationContext)
        nativeSetWebViewCallback(enginePtr)
    }

    /**
     * Register or replace host-provided tool schemas from an OpenAI tools JSON array.
     * Pass `"[]"` to clear host tools.
     */
    fun setHostTools(toolsJson: String) {
        check(enginePtr != 0L) { "Engine closed" }
        nativeSetHostTools(enginePtr, toolsJson)
    }

    /**
     * Register listener for host tools and ask_user_question clarification requests.
     * Pass null to clear the listener and detach native host callbacks for this engine.
     */
    fun setHostToolListener(listener: HostToolListener?) {
        check(enginePtr != 0L) { "Engine closed" }
        this.hostToolListener = listener
        if (listener != null) {
            activeAgents[enginePtr] = this
            nativeSetHostCallbacks(enginePtr)
        } else {
            nativeClearHostCallbacks(enginePtr)
        }
    }

    fun completeHostTool(callId: String, ok: Boolean, output: String): Boolean {
        check(enginePtr != 0L) { "Engine closed" }
        return nativeHostToolResult(enginePtr, callId, if (ok) 1 else 0, output) == 0
    }

    /**
     * Set the system-prompt identity (`You are {name}…`).
     * Pass null or blank to reset to `PhoneBuddy`.
     */
    fun setAgentName(name: String?) {
        check(enginePtr != 0L) { "Engine closed" }
        nativeSetAgentName(enginePtr, name)
    }

    /** Set or clear extra product instructions appended to the system prompt. */
    fun setSystemPromptExtra(extra: String?) {
        check(enginePtr != 0L) { "Engine closed" }
        nativeSetSystemPromptExtra(enginePtr, extra)
    }

    @Synchronized
    internal fun completeWebView(callId: String, ok: Boolean, output: String) {
        if (enginePtr != 0L) {
            nativeWebViewResult(enginePtr, callId, if (ok) 1 else 0, output)
        }
    }

    @Synchronized
    override fun close() {
        if (enginePtr != 0L) {
            activeAgents.remove(enginePtr)
            hostToolListener = null
            SystemWebViewHost.detach(this)
            nativeClearHostCallbacks(enginePtr)
            nativeClearWebViewCallback(enginePtr)
            nativeFreeEngine(enginePtr)
            enginePtr = 0L
        }
    }

    companion object {
        init {
            System.loadLibrary("phone_buddy_ffi")
        }

        private val activeAgents = java.util.concurrent.ConcurrentHashMap<Long, NativeAgent>()

        @JvmStatic
        private external fun nativeNewEngine(configJson: String): Long

        @JvmStatic
        private external fun nativeFreeEngine(enginePtr: Long)

        @JvmStatic
        private external fun nativeChat(
            enginePtr: Long,
            sessionId: String,
            userInput: String,
            listener: EventListener?
        ): String?

        @JvmStatic
        private external fun nativeCancel(enginePtr: Long, sessionId: String)

        @JvmStatic
        private external fun nativeGetSession(enginePtr: Long, sessionId: String): String?

        @JvmStatic
        private external fun nativeListSessions(enginePtr: Long): String?

        @JvmStatic
        private external fun nativeDeleteSession(enginePtr: Long, sessionId: String): Int

        @JvmStatic
        private external fun nativeSetHostCallbacks(enginePtr: Long)

        @JvmStatic
        private external fun nativeClearHostCallbacks(enginePtr: Long)

        @JvmStatic
        private external fun nativeSetHostTools(enginePtr: Long, toolsJson: String)

        @JvmStatic
        private external fun nativeHostToolResult(
            enginePtr: Long,
            callId: String,
            ok: Int,
            output: String
        ): Int

        @JvmStatic
        fun onWebViewFetch(enginePtr: Long, callId: String, requestJson: String) {
            val agent = activeAgents[enginePtr]
            if (agent == null) {
                if (enginePtr != 0L) {
                    nativeWebViewResult(enginePtr, callId, 0, "no active NativeAgent for engine")
                }
                return
            }
            SystemWebViewHost.onFetch(agent, callId, requestJson)
        }

        @JvmStatic
        fun onHostToolRequest(enginePtr: Long, callId: String, name: String, argumentsJson: String) {
            val agent = activeAgents[enginePtr]
            val listener = agent?.hostToolListener
            if (agent != null && listener != null) {
                listener.onHostToolRequest(callId, name, argumentsJson)
            } else if (enginePtr != 0L) {
                nativeHostToolResult(enginePtr, callId, 0, "no HostToolListener registered for engine")
            }
        }

        @JvmStatic
        private external fun nativeSetWebViewCallback(enginePtr: Long)

        @JvmStatic
        private external fun nativeClearWebViewCallback(enginePtr: Long)

        @JvmStatic
        private external fun nativeWebViewResult(
            enginePtr: Long,
            callId: String,
            ok: Int,
            output: String
        ): Int

        @JvmStatic
        private external fun nativeSetAgentName(enginePtr: Long, name: String?)

        @JvmStatic
        private external fun nativeSetSystemPromptExtra(enginePtr: Long, extra: String?)
    }
}

class NativeRuntime(routingJson: String, rootDir: String) : AutoCloseable {
    private var runtimePtr: Long = 0

    init {
        runtimePtr = nativeNew(routingJson, rootDir)
    }

    fun updateRouting(routingJson: String) {
        check(runtimePtr != 0L) { "Runtime closed" }
        nativeUpdateRouting(runtimePtr, routingJson)
    }

    fun createEngine(configJson: String, mainPoolId: String = "main", context: Context? = null): NativeAgent {
        check(runtimePtr != 0L) { "Runtime closed" }
        val ptr = nativeCreateEngine(runtimePtr, configJson, mainPoolId)
        check(ptr != 0L) { "Engine creation failed" }
        return NativeAgent(ptr, context)
    }

    fun generateText(requestJson: String, listener: GenerateTextListener? = null): String {
        check(runtimePtr != 0L) { "Runtime closed" }
        return nativeGenerateTextAsync(runtimePtr, requestJson, listener)
            ?: throw IllegalStateException("generateText returned no operation id")
    }

    fun cancel(operationId: String) {
        if (runtimePtr != 0L) {
            nativeCancelOperation(runtimePtr, operationId)
        }
    }

    @Synchronized
    override fun close() {
        if (runtimePtr != 0L) {
            nativeFree(runtimePtr)
            runtimePtr = 0L
        }
    }

    companion object {
        init {
            System.loadLibrary("phone_buddy_ffi")
        }

        @JvmStatic
        private external fun nativeNew(routingJson: String, rootDir: String): Long

        @JvmStatic
        private external fun nativeFree(runtimePtr: Long)

        @JvmStatic
        private external fun nativeUpdateRouting(runtimePtr: Long, routingJson: String)

        @JvmStatic
        private external fun nativeCreateEngine(
            runtimePtr: Long,
            configJson: String,
            mainPoolId: String?
        ): Long

        @JvmStatic
        private external fun nativeGenerateTextAsync(
            runtimePtr: Long,
            requestJson: String,
            listener: GenerateTextListener?
        ): String?

        @JvmStatic
        private external fun nativeCancelOperation(runtimePtr: Long, operationId: String)
    }
}

private object SystemWebViewHost {
    private const val TAG = "PhoneBuddy-WebView"
    private const val SETTLE_QUIET_TICKS = 2
    private const val SETTLE_POLL_MS = 250L
    private const val SETTLE_CAP_MS = 2_500L
    /** Quiet-period probe. Returns how many consecutive polls saw no DOM mutations after load. */
    private const val SETTLE_JS = """
        (function(){
          var root = document.documentElement;
          if (!root) return 0;
          if (!window.__pbObs) {
            window.__pbChanges = 0;
            window.__pbStable = 0;
            window.__pbLast = 0;
            window.__pbObs = new MutationObserver(function(){ window.__pbChanges++; });
            window.__pbObs.observe(root, {subtree:true, childList:true, attributes:true, characterData:true});
          }
          if (document.readyState !== 'complete' || window.__pbChanges !== window.__pbLast) {
            window.__pbStable = 0;
            window.__pbLast = window.__pbChanges;
            return 0;
          }
          window.__pbStable++;
          return window.__pbStable;
        })()
    """
    private val main = Handler(Looper.getMainLooper())
    private val contexts = java.util.concurrent.ConcurrentHashMap<NativeAgent, Context>()
    private val queue = ArrayDeque<QueuedFetch>()
    private var active = false
    private var webView: WebView? = null
    private var webViewOwner: NativeAgent? = null
    private var pendingCallId: String? = null
    private var pendingOwner: NativeAgent? = null
    private var timeoutRunnable: Runnable? = null
    private var settleRunnable: Runnable? = null
    private var settleStartedAt = 0L
    private var settleGeneration = 0
    private var pageFinished = false
    private var capturing = false

    private data class QueuedFetch(
        val owner: NativeAgent,
        val callId: String,
        val requestJson: String,
    )

    @JvmStatic
    fun install(owner: NativeAgent, context: Context) {
        contexts[owner] = context.applicationContext
        Log.i(TAG, "Installed SystemWebViewHost for agent")
    }

    @JvmStatic
    fun detach(owner: NativeAgent) {
        val wasInstalledOwner = contexts.remove(owner) != null
        main.post {
            val dropped = queue.filter { it.owner === owner }
            queue.removeAll { it.owner === owner }
            for (job in dropped) {
                job.owner.completeWebView(job.callId, false, "SystemWebViewHost detached")
            }
            if (pendingOwner === owner) {
                finish(false, "SystemWebViewHost detached")
            } else {
                releaseWebView(owner)
            }
        }
        if (wasInstalledOwner) {
            Log.i(TAG, "Detached SystemWebViewHost for agent")
        }
    }

    @JvmStatic
    fun onFetch(owner: NativeAgent, callId: String, requestJson: String) {
        Log.d(TAG, "onFetch callback received from native engine: callId=$callId")
        main.post {
            queue.addLast(QueuedFetch(owner, callId, requestJson))
            drain()
        }
    }

    /** One WebView is shared. Later fetches wait instead of cancelling the one in flight. */
    private fun drain() {
        if (active) return
        val next = queue.removeFirstOrNull() ?: return
        active = true
        start(next.owner, next.callId, next.requestJson)
    }

    private fun reject(owner: NativeAgent, callId: String, message: String) {
        Log.w(TAG, "Reject WebView request: callId=$callId, reason=$message")
        owner.completeWebView(callId, false, message)
        active = false
        drain()
    }

    private fun start(owner: NativeAgent, callId: String, requestJson: String) {
        val context = contexts[owner]
        if (context == null) {
            Log.w(TAG, "Cannot start WebView fetch (owner=$owner, context=null)")
            reject(owner, callId, "SystemWebViewHost is not installed for engine")
            return
        }

        val obj = try {
            JSONObject(requestJson)
        } catch (e: Exception) {
            Log.e(TAG, "Invalid WebView request JSON: ${e.message}")
            reject(owner, callId, "invalid WebView request JSON: ${e.message}")
            return
        }

        val url = obj.optString("url")
        if (url.isNullOrBlank()) {
            Log.e(TAG, "WebView request missing URL for callId=$callId")
            reject(owner, callId, "WebView request missing url")
            return
        }
        val method = obj.optString("method", "GET").uppercase()
        val body = obj.optString("body", "")
        val timeoutMs = obj.optLong("timeout_ms", 20_000L)
        val headersObj = obj.optJSONObject("headers")

        val view = ensureWebView(context, owner)
        pendingCallId = callId
        pendingOwner = owner
        pageFinished = false
        capturing = false
        settleStartedAt = 0L

        // Custom headers
        val headerMap = HashMap<String, String>()
        if (headersObj != null) {
            val keys = headersObj.keys()
            while (keys.hasNext()) {
                val k = keys.next()
                val v = headersObj.optString(k, "")
                if (k.equals("User-Agent", ignoreCase = true) && v.isNotBlank()) {
                    view.settings.userAgentString = v
                } else {
                    headerMap[k] = v
                }
            }
        }

        Log.i(
            TAG,
            "▶ [HeadlessWebView] Starting fetch: callId=$callId, method=$method, url=$url, timeout=${timeoutMs}ms, hasCustomHeaders=${headerMap.isNotEmpty()}"
        )

        val timeout = Runnable {
            if (pageFinished && !capturing && webView != null && pendingCallId == callId) {
                Log.w(TAG, "✖ [HeadlessWebView] Timed out during settle; capturing current DOM: url=$url, callId=$callId")
                captureHtml(webView!!, callId, url, settleGeneration)
            } else if (!capturing) {
                Log.w(TAG, "✖ [HeadlessWebView] Navigation timed out after ${timeoutMs}ms: url=$url, callId=$callId")
                finish(false, "Android WebView navigation timed out")
            }
        }
        timeoutRunnable = timeout
        main.postDelayed(timeout, timeoutMs)

        if (method == "POST") {
            view.postUrl(url, body.toByteArray(StandardCharsets.UTF_8))
        } else {
            if (headerMap.isNotEmpty()) {
                view.loadUrl(url, headerMap)
            } else {
                view.loadUrl(url)
            }
        }
    }

    private fun ensureWebView(context: Context, owner: NativeAgent): WebView {
        webView?.let {
            if (webViewOwner === owner) {
                return it
            }
            releaseWebView()
        }
        val view = WebView(context)
        view.settings.javaScriptEnabled = true
        view.settings.domStorageEnabled = true
        view.settings.useWideViewPort = true
        view.settings.loadWithOverviewMode = true
        // A zero-size WebView skips layout-dependent sections. Give it a phone
        // viewport even though it is not attached to a window.
        val width = 1080
        val height = 2400
        view.measure(
            View.MeasureSpec.makeMeasureSpec(width, View.MeasureSpec.EXACTLY),
            View.MeasureSpec.makeMeasureSpec(height, View.MeasureSpec.EXACTLY)
        )
        view.layout(0, 0, width, height)
        view.webViewClient = object : WebViewClient() {
            override fun onPageFinished(view: WebView, url: String) {
                if (view !== webView) return
                val callId = pendingCallId ?: return
                pageFinished = true
                settleStartedAt = SystemClock.uptimeMillis()
                settleGeneration += 1
                val generation = settleGeneration
                Log.i(TAG, "Page finished; waiting for DOM to settle: callId=$callId, url=$url")
                scheduleSettle(view, callId, url, generation, 0L)
            }

            @Deprecated("Deprecated in Java")
            override fun onReceivedError(
                view: WebView,
                errorCode: Int,
                description: String?,
                failingUrl: String?
            ) {
                if (view !== webView || pendingCallId == null) return
                Log.e(
                    TAG,
                    "✖ [HeadlessWebView] Navigation Error: callId=$pendingCallId, url=$failingUrl, errorCode=$errorCode, desc=$description"
                )
                finish(false, description ?: "WebView error $errorCode")
            }
        }
        webView = view
        webViewOwner = owner
        return view
    }

    private fun scheduleSettle(view: WebView, callId: String, url: String, generation: Int, delayMs: Long) {
        settleRunnable?.let { main.removeCallbacks(it) }
        val runnable = Runnable {
            if (view !== webView || pendingCallId != callId || capturing || generation != settleGeneration) return@Runnable
            val elapsed = SystemClock.uptimeMillis() - settleStartedAt
            if (elapsed >= SETTLE_CAP_MS) {
                captureHtml(view, callId, url, generation)
                return@Runnable
            }
            view.evaluateJavascript(SETTLE_JS) { value ->
                if (view !== webView || pendingCallId != callId || capturing || generation != settleGeneration) return@evaluateJavascript
                val stable = value?.trim()?.trim('"')?.toIntOrNull() ?: 0
                if (stable >= SETTLE_QUIET_TICKS) {
                    captureHtml(view, callId, url, generation)
                } else {
                    scheduleSettle(view, callId, url, generation, SETTLE_POLL_MS)
                }
            }
        }
        settleRunnable = runnable
        main.postDelayed(runnable, delayMs)
    }

    private fun captureHtml(view: WebView, callId: String, url: String, generation: Int) {
        if (capturing || pendingCallId != callId || view !== webView || generation != settleGeneration) return
        capturing = true
        settleRunnable?.let { main.removeCallbacks(it) }
        settleRunnable = null
        view.evaluateJavascript(
            "(function(){return document.documentElement ? document.documentElement.outerHTML : '';})()"
        ) { value ->
            if (view === webView && pendingCallId == callId) {
                val html = decodeJsString(value)
                Log.i(
                    TAG,
                    "✔ [HeadlessWebView] Succeeded loading HTML: callId=$callId, url=$url, html_bytes=${html.length}"
                )
                finish(true, html)
            }
        }
    }

    private fun finish(ok: Boolean, output: String) {
        val callId = pendingCallId ?: return
        val owner = pendingOwner
        pendingCallId = null
        pendingOwner = null
        pageFinished = false
        capturing = false
        timeoutRunnable?.let { main.removeCallbacks(it) }
        timeoutRunnable = null
        settleRunnable?.let { main.removeCallbacks(it) }
        settleRunnable = null
        owner?.let { releaseWebView(it) }
        Log.d(TAG, "Completed WebView request: callId=$callId, ok=$ok, output_len=${output.length}")
        owner?.completeWebView(callId, ok, output)
        active = false
        drain()
    }

    /** Release the current page so its DOM, JavaScript, and renderer resources cannot
     * remain active between headless fetches. Must be called on the main thread. */
    private fun releaseWebView(expectedOwner: NativeAgent? = null) {
        if (expectedOwner != null && webViewOwner !== expectedOwner) return
        val view = webView
        webView = null
        webViewOwner = null
        if (view != null) {
            view.stopLoading()
            view.webViewClient = WebViewClient()
            view.removeAllViews()
            view.destroy()
        }
    }

    private fun decodeJsString(value: String?): String {
        if (value.isNullOrBlank() || value == "null") {
            return ""
        }
        return try {
            JSONTokener(value).nextValue() as? String ?: value
        } catch (_: Exception) {
            value
        }
    }
}
