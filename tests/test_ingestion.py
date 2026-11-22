import unittest
from types import SimpleNamespace
from unittest.mock import patch

from backend.ingestion import (
    _youtube_video_id,
    chunk_and_store,
    extract_transcript_from_youtube,
    fetch_html,
    main,
)


class YouTubeTranscriptTests(unittest.TestCase):
    def test_extracts_id_from_supported_youtube_urls(self):
        video_id = "Ty8gcCKuwNI"
        urls = (
            f"https://youtu.be/{video_id}",
            f"https://www.youtube.com/watch?v={video_id}&t=30",
            f"https://www.youtube.com/shorts/{video_id}",
            f"https://www.youtube.com/embed/{video_id}",
        )

        for url in urls:
            with self.subTest(url=url):
                self.assertEqual(_youtube_video_id(url), video_id)

    def test_rejects_non_youtube_url(self):
        with self.assertRaisesRegex(ValueError, "valid YouTube video URL"):
            _youtube_video_id("https://example.com/watch?v=Ty8gcCKuwNI")

    def test_fetches_english_transcript_as_plain_text(self):
        transcript = SimpleNamespace(
            snippets=[
                SimpleNamespace(text="First caption."),
                SimpleNamespace(text="Second caption."),
            ]
        )
        with patch(
            "backend.ingestion.YouTubeTranscriptApi"
        ) as transcript_api:
            transcript_api.return_value.fetch.return_value = transcript

            result = extract_transcript_from_youtube(
                "https://youtu.be/Ty8gcCKuwNI"
            )

        self.assertEqual(result, "First caption.\nSecond caption.")
        transcript_api.return_value.fetch.assert_called_once_with(
            "Ty8gcCKuwNI", languages=["en", "hi"]
        )

    def test_pdf_chunks_keep_original_one_based_page_numbers(self):
        splitter = SimpleNamespace()
        splitter.create_documents = lambda texts, metadatas: [
            SimpleNamespace(page_content=text, metadata=metadata)
            for text, metadata in zip(texts, metadatas)
        ]

        with (
            patch(
                "backend.ingestion.get_embedder",
                return_value=SimpleNamespace(
                    embed_documents=lambda texts: [[0.1] for _ in texts]
                ),
            ),
            patch("backend.ingestion.upsert_chunks", return_value=[10, 11]) as upsert,
        ):
            ids = chunk_and_store(
                "First page\n\nThird page",
                "lecture.pdf",
                splitter,
                page_texts=["First page", "", "Third page"],
            )

        self.assertEqual(ids, [10, 11])
        chunks, source, embeddings = upsert.call_args.args
        self.assertEqual(source, "lecture.pdf")
        self.assertEqual([chunk.metadata["page"] for chunk in chunks], [1, 3])
        self.assertEqual(embeddings, [[0.1], [0.1]])


    def test_pdf_source_is_the_file_name_not_the_temp_path(self):
        with (
            patch("backend.ingestion.extract_pages_from_pdf", return_value=["Text"]),
            patch("backend.ingestion.chunk_and_store", return_value=[1]) as store,
            patch("pathlib.Path.is_file", return_value=True),
        ):
            main(["--pdf", "/tmp/rag-upload-x8k2/notes.pdf"])

        self.assertEqual(store.call_args.kwargs["source"], "notes.pdf")


def _fake_addrinfo(ip):
    return lambda host, port: [(None, None, None, "", (ip, 0))]


class FetchHtmlSafetyTests(unittest.TestCase):
    def test_rejects_non_http_schemes(self):
        for url in ("file:///etc/passwd", "ftp://example.com/x", "notaurl"):
            with self.subTest(url=url), self.assertRaisesRegex(ValueError, "http"):
                fetch_html(url)

    def test_rejects_private_and_metadata_addresses(self):
        for ip in ("127.0.0.1", "10.0.0.5", "169.254.169.254", "192.168.1.1", "::1"):
            with (
                self.subTest(ip=ip),
                patch("backend.ingestion.socket.getaddrinfo", _fake_addrinfo(ip)),
                patch("backend.ingestion.requests.get") as get,
                self.assertRaisesRegex(ValueError, "private or internal"),
            ):
                fetch_html("http://internal.example/")
            get.assert_not_called()

    def test_redirect_to_internal_address_is_blocked(self):
        redirect = SimpleNamespace(
            is_redirect=True, headers={"Location": "http://169.254.169.254/latest"}
        )
        resolve = {"public.example": "93.184.216.34", "169.254.169.254": "169.254.169.254"}
        with (
            patch(
                "backend.ingestion.socket.getaddrinfo",
                lambda host, port: [(None, None, None, "", (resolve[host], 0))],
            ),
            patch("backend.ingestion.requests.get", return_value=redirect) as get,
            self.assertRaisesRegex(ValueError, "private or internal"),
        ):
            fetch_html("https://public.example/page")
        get.assert_called_once()

    def test_public_page_is_fetched(self):
        page = SimpleNamespace(is_redirect=False, text="<p>hi</p>", raise_for_status=lambda: None)
        with (
            patch("backend.ingestion.socket.getaddrinfo", _fake_addrinfo("93.184.216.34")),
            patch("backend.ingestion.requests.get", return_value=page),
        ):
            self.assertEqual(fetch_html("https://public.example/"), "<p>hi</p>")


if __name__ == "__main__":
    unittest.main()
