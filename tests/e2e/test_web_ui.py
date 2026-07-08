"""
E2E tests for the RAG-Agent web UI (web/index.html).

Tests are grouped into:
  1. Page load & initial state
  2. New Chat button
  3. Composer behaviour (keyboard shortcuts, auto-grow, disable-while-busy)
  4. Message rendering (user bubble, assistant typing indicator, SSE stream)
  5. Conversation sidebar (creation, selection, deletion)
  6. Sources rendering
  7. Document upload UI
  8. Error handling (API failure → toast + error bubble)
"""

from __future__ import annotations

from playwright.sync_api import BrowserContext, Page, expect

# ---------------------------------------------------------------------------
# 1. Page load & initial state
# ---------------------------------------------------------------------------


class TestPageLoad:
    def test_page_title(self, page: Page) -> None:
        expect(page).to_have_title("RAG Agent · Chat")

    def test_empty_state_visible(self, page: Page) -> None:
        expect(page.locator("#empty")).to_be_visible()

    def test_empty_state_heading(self, page: Page) -> None:
        expect(page.locator("#empty h1")).to_have_text("RAG Agent")

    def test_composer_visible(self, page: Page) -> None:
        expect(page.locator("#composer")).to_be_visible()

    def test_textarea_is_focused(self, page: Page) -> None:
        """The textarea should receive autofocus on load."""
        expect(page.locator("#input")).to_be_focused()

    def test_send_button_enabled_on_load(self, page: Page) -> None:
        # Button is enabled (not disabled) when there's nothing in-flight.
        assert not page.locator("#send").is_disabled()

    def test_sidebar_brand_visible(self, page: Page) -> None:
        expect(page.locator("#sidebar .brand")).to_be_visible()

    def test_new_chat_button_visible(self, page: Page) -> None:
        expect(page.locator("#new-chat")).to_be_visible()

    def test_upload_btn_visible(self, page: Page) -> None:
        expect(page.locator("#upload-btn")).to_be_visible()

    def test_no_conversation_items_on_fresh_load(self, page: Page) -> None:
        """No conversation history items should appear on a fresh session."""
        expect(page.locator(".conv")).to_have_count(0)


# ---------------------------------------------------------------------------
# 2. New Chat button
# ---------------------------------------------------------------------------


class TestNewChat:
    def test_new_chat_clears_to_empty_state(self, page_with_mock_api: Page) -> None:
        p = page_with_mock_api
        # Send a message to create a conversation first.
        p.locator("#input").fill("Hello")
        p.locator("#send").click()
        p.wait_for_selector(".msg-row.user")
        # Click New Chat → empty state should reappear.
        p.locator("#new-chat").click()
        expect(p.locator("#empty")).to_be_visible()

    def test_new_chat_deselects_active_conversation(self, page_with_mock_api: Page) -> None:
        p = page_with_mock_api
        p.locator("#input").fill("Hi there")
        p.locator("#send").click()
        # Wait for streaming to finish — newChat() is a no-op while streaming==true.
        p.wait_for_selector(".msg-row.assistant .bubble:not(:has(.typing))", timeout=10000)
        p.locator("#new-chat").click()
        expect(p.locator(".conv.active")).to_have_count(0)


# ---------------------------------------------------------------------------
# 3. Composer behaviour
# ---------------------------------------------------------------------------


class TestComposer:
    def test_empty_submit_does_not_send(self, page: Page) -> None:
        """Submitting an empty textarea should not create any message."""
        page.locator("#send").click()
        expect(page.locator(".msg-row")).to_have_count(0)

    def test_enter_submits_message(self, page_with_mock_api: Page) -> None:
        p = page_with_mock_api
        p.locator("#input").fill("Test Enter key")
        p.keyboard.press("Enter")
        expect(p.locator(".msg-row.user")).to_have_count(1)

    def test_shift_enter_adds_newline(self, page: Page) -> None:
        """Shift+Enter should not submit — it should add a line break."""
        inp = page.locator("#input")
        inp.click()
        inp.type("Line one")
        page.keyboard.press("Shift+Enter")
        inp.type("Line two")
        # No message sent — empty state still visible.
        expect(page.locator("#empty")).to_be_visible()
        # Value contains newline.
        value = inp.input_value()
        assert "\n" in value

    def test_textarea_clears_after_submit(self, page_with_mock_api: Page) -> None:
        p = page_with_mock_api
        p.locator("#input").fill("clear me")
        p.locator("#send").click()
        # After submission the textarea should be empty.
        expect(p.locator("#input")).to_have_value("")

    def test_send_button_disabled_while_streaming(self, page_with_mock_api: Page) -> None:
        """
        Freeze the chat fetch with a never-resolving JS Promise so that the
        streaming=true / setSending(true) state is stable during the assertion.
        Using time.sleep() inside a Playwright route handler blocks the sync
        event loop and makes the assertion race against itself.
        """
        p = page_with_mock_api
        # Patch window.fetch so that chat/stream requests hang indefinitely.
        p.evaluate("""
            () => {
                const orig = window.fetch;
                window.__fetchFrozen = true;
                window.fetch = function(...args) {
                    if (window.__fetchFrozen &&
                        typeof args[0] === 'string' &&
                        args[0].includes('chat/stream')) {
                        return new Promise(() => {});  // never resolves
                    }
                    return orig.apply(this, args);
                };
            }
        """)
        p.locator("#input").fill("streaming check")
        p.locator("#send").click()
        # setSending(true) is called synchronously before the awaited fetch.
        expect(p.locator("#send")).to_be_disabled()


# ---------------------------------------------------------------------------
# 4. Message rendering
# ---------------------------------------------------------------------------


class TestMessageRendering:
    def test_user_bubble_appears(self, page_with_mock_api: Page) -> None:
        p = page_with_mock_api
        p.locator("#input").fill("My question")
        p.locator("#send").click()
        row = p.locator(".msg-row.user")
        expect(row).to_be_visible()
        expect(row.locator(".bubble")).to_have_text("My question")

    def test_typing_indicator_shown_while_streaming(self, page_with_mock_api: Page) -> None:
        """The animated dots (.typing) must appear before the answer arrives."""
        p = page_with_mock_api
        # Freeze fetch the same way as the disabled-button test so the typing
        # indicator stays on screen while we assert.
        p.evaluate("""
            () => {
                const orig = window.fetch;
                window.__fetchFrozen = true;
                window.fetch = function(...args) {
                    if (window.__fetchFrozen &&
                        typeof args[0] === 'string' &&
                        args[0].includes('chat/stream')) {
                        return new Promise(() => {});  // never resolves
                    }
                    return orig.apply(this, args);
                };
            }
        """)
        p.locator("#input").fill("typing dots check")
        p.locator("#send").click()
        # setSending(true) is synchronous; typing dots are rendered before await fetch.
        expect(p.locator(".typing")).to_be_visible()

    def test_assistant_message_rendered(self, page_with_mock_api: Page) -> None:
        p = page_with_mock_api
        p.locator("#input").fill("What does the doc say?")
        p.locator("#send").click()
        # Wait for the assistant bubble (typing dots replaced by text).
        row = p.locator(".msg-row.assistant")
        expect(row).to_be_visible()
        # The SSE mock returns "Hello world".
        expect(row.locator(".bubble")).to_contain_text("Hello world", timeout=8000)

    def test_empty_state_hidden_after_message(self, page_with_mock_api: Page) -> None:
        p = page_with_mock_api
        p.locator("#input").fill("hide empty state")
        p.locator("#send").click()
        expect(p.locator("#empty")).to_have_count(0)

    def test_whitespace_only_message_not_sent(self, page_with_mock_api: Page) -> None:
        p = page_with_mock_api
        p.locator("#input").fill("   ")
        p.locator("#send").click()
        expect(p.locator(".msg-row")).to_have_count(0)


# ---------------------------------------------------------------------------
# 5. Conversation sidebar
# ---------------------------------------------------------------------------


class TestSidebar:
    def test_conversation_appears_in_sidebar(self, page_with_mock_api: Page) -> None:
        p = page_with_mock_api
        p.locator("#input").fill("First question")
        p.locator("#send").click()
        expect(p.locator(".conv")).to_have_count(1, timeout=8000)

    def test_conversation_title_matches_first_message(self, page_with_mock_api: Page) -> None:
        p = page_with_mock_api
        p.locator("#input").fill("Unique question title")
        p.locator("#send").click()
        expect(p.locator(".conv")).to_have_count(1, timeout=8000)
        expect(p.locator(".conv span").first).to_contain_text("Unique question title")

    def test_active_class_on_current_conversation(self, page_with_mock_api: Page) -> None:
        p = page_with_mock_api
        p.locator("#input").fill("Active conv check")
        p.locator("#send").click()
        expect(p.locator(".conv.active")).to_have_count(1, timeout=8000)

    def test_delete_conversation_removes_it(self, page_with_mock_api: Page) -> None:
        p = page_with_mock_api
        p.locator("#input").fill("To be deleted")
        p.locator("#send").click()
        expect(p.locator(".conv")).to_have_count(1, timeout=8000)
        # Hover to reveal delete button, then click it.
        p.locator(".conv").hover()
        p.locator(".conv .del").click()
        expect(p.locator(".conv")).to_have_count(0)

    def test_delete_conversation_shows_empty_state(self, page_with_mock_api: Page) -> None:
        p = page_with_mock_api
        p.locator("#input").fill("Delete then empty")
        p.locator("#send").click()
        expect(p.locator(".conv")).to_have_count(1, timeout=8000)
        p.locator(".conv").hover()
        p.locator(".conv .del").click()
        expect(p.locator("#empty")).to_be_visible()

    def test_selecting_conversation_loads_messages(self, page_with_mock_api: Page) -> None:
        p = page_with_mock_api
        # Send a message to create conv A.
        p.locator("#input").fill("Conv A message")
        p.locator("#send").click()
        p.wait_for_selector(".msg-row.assistant .bubble:not(:has(.typing))", timeout=8000)
        # Click New Chat then re-select the original conv.
        p.locator("#new-chat").click()
        expect(p.locator("#empty")).to_be_visible()
        p.locator(".conv").first.click()
        expect(p.locator(".msg-row.user")).to_be_visible()


# ---------------------------------------------------------------------------
# 6. Sources rendering
# ---------------------------------------------------------------------------


class TestSources:
    def test_sources_details_rendered(self, page_with_mock_api: Page) -> None:
        """The mock SSE sends sources=['doc1.pdf']; a <details> should appear."""
        p = page_with_mock_api
        p.locator("#input").fill("Show me sources")
        p.locator("#send").click()
        expect(p.locator("details.sources")).to_be_visible(timeout=8000)

    def test_sources_chip_content(self, page_with_mock_api: Page) -> None:
        p = page_with_mock_api
        p.locator("#input").fill("Chip check")
        p.locator("#send").click()
        expect(p.locator("details.sources .chip")).to_contain_text("doc1.pdf", timeout=8000)

    def test_sources_summary_count(self, page_with_mock_api: Page) -> None:
        p = page_with_mock_api
        p.locator("#input").fill("Count check")
        p.locator("#send").click()
        expect(p.locator("details.sources summary")).to_contain_text("(1)", timeout=8000)


# ---------------------------------------------------------------------------
# 7. Document upload UI
# ---------------------------------------------------------------------------


class TestDocumentUpload:
    def test_collection_input_accepts_text(self, page: Page) -> None:
        page.locator("#collection").fill("my-collection")
        expect(page.locator("#collection")).to_have_value("my-collection")

    def test_upload_btn_triggers_file_input(self, page: Page) -> None:
        """Clicking upload btn should cause the hidden file input to receive a click."""
        # We attach a listener on file-input to detect the programmatic click.
        triggered = page.evaluate(
            """() => {
                let clicked = false;
                const input = document.getElementById('file-input');
                input.addEventListener('click', () => { clicked = true; }, { once: true });
                document.getElementById('upload-btn').click();
                return clicked;
            }"""
        )
        assert triggered is True

    def test_upload_success_shows_status(self, page_with_mock_api: Page) -> None:
        """Simulate a file upload by injecting a File and triggering the change event."""
        p = page_with_mock_api
        # Use evaluate to fake a FileList on the hidden input and fire 'change'.
        p.evaluate(
            """() => {
                const blob = new Blob(['hello'], { type: 'text/plain' });
                const file = new File([blob], 'test.txt', { type: 'text/plain' });
                const dt = new DataTransfer();
                dt.items.add(file);
                const inp = document.getElementById('file-input');
                Object.defineProperty(inp, 'files', { value: dt.files, configurable: true });
                inp.dispatchEvent(new Event('change', { bubbles: true }));
            }"""
        )
        # The upload-status div should eventually show the success message.
        expect(p.locator("#upload-status")).to_contain_text("Ingested", timeout=8000)


# ---------------------------------------------------------------------------
# 8. Error handling
# ---------------------------------------------------------------------------


class TestErrorHandling:
    def test_api_error_shows_error_bubble(self, context: BrowserContext, web_server: str) -> None:
        """When the chat API returns 500, an error indicator must appear in the bubble."""
        p = context.new_page()
        p.route(
            "**/api/v1/chat/stream",
            lambda route: route.fulfill(
                status=500,
                headers={"Content-Type": "application/json"},
                body='{"detail":"Internal server error"}',
            ),
        )
        p.goto(web_server)
        p.locator("#input").fill("trigger error")
        p.locator("#send").click()
        # The assistant bubble should contain an error indicator.
        expect(p.locator(".msg-row.assistant .bubble em")).to_be_visible(timeout=8000)
        p.close()

    def test_api_error_shows_toast(self, context: BrowserContext, web_server: str) -> None:
        """A visible toast notification must appear on API failure."""
        p = context.new_page()
        p.route(
            "**/api/v1/chat/stream",
            lambda route: route.fulfill(
                status=503,
                headers={"Content-Type": "application/json"},
                body='{"detail":"Service unavailable"}',
            ),
        )
        p.goto(web_server)
        p.locator("#input").fill("service down")
        p.locator("#send").click()
        expect(p.locator("#toast.show")).to_be_visible(timeout=8000)
        p.close()

    def test_send_button_re_enabled_after_error(
        self, context: BrowserContext, web_server: str
    ) -> None:
        """After an error the composer must be usable again (not stuck disabled)."""
        p = context.new_page()
        p.route(
            "**/api/v1/chat/stream",
            lambda route: route.fulfill(
                status=500,
                headers={"Content-Type": "application/json"},
                body='{"detail":"boom"}',
            ),
        )
        p.goto(web_server)
        p.locator("#input").fill("fail then recover")
        p.locator("#send").click()
        # After error finishes, the send button must become enabled again.
        expect(p.locator("#send")).not_to_be_disabled(timeout=8000)
        p.close()
