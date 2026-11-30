"""Tkinter client for the explicit Mission 14.30 local demo API."""
from __future__ import annotations

import json
import queue
import threading
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


class _RejectRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _open_local(request: Request, timeout: float):
    return build_opener(ProxyHandler({}), _RejectRedirects).open(request, timeout=timeout)


def validate_documents(payload: object) -> list[dict]:
    if not isinstance(payload, dict) or not isinstance(payload.get("documents"), list):
        raise ValueError("Invalid document-list response.")
    documents=[]
    for item in payload["documents"]:
        if (not isinstance(item, dict) or not isinstance(item.get("document_id"), str)
                or not isinstance(item.get("file_name"), str)
                or not isinstance(item.get("indexed"), bool)):
            raise ValueError("Invalid document entry.")
        documents.append(item)
    return documents


def validate_ask(payload: object) -> dict:
    keys={"question","pdf_evidence_sufficient","answer","accepted","status","generation_mode","audit","pdf_sources","web_research","selected_document_id"}
    if not isinstance(payload,dict) or not keys.issubset(payload):
        raise ValueError("Incomplete /ask response.")
    if (not isinstance(payload["question"],str) or type(payload["pdf_evidence_sufficient"]) is not bool
            or not isinstance(payload["answer"],str) or type(payload["accepted"]) is not bool
            or not isinstance(payload["generation_mode"],str) or not isinstance(payload["pdf_sources"],list)):
        raise ValueError("Invalid /ask response fields.")
    for citation in payload["pdf_sources"]:
        if (not isinstance(citation,dict) or not isinstance(citation.get("source"),str)
                or not isinstance(citation.get("page"),int) or isinstance(citation.get("page"),bool)):
            raise ValueError("Invalid citation entry.")
    return payload


class KrithDesktop:
    def __init__(self, root: tk.Tk, *, api_base="http://127.0.0.1:8001", timeout=180,
                 max_pdf_bytes=25*1024*1024):
        parsed=urlsplit(api_base)
        if (parsed.scheme!="http" or parsed.hostname!="127.0.0.1" or parsed.port!=8001
                or parsed.path not in {"","/"} or parsed.username or parsed.password or parsed.query or parsed.fragment):
            raise ValueError("Mission 14.30 connects only to its 127.0.0.1:8001 candidate API.")
        self.root=root; self.api_base=api_base.rstrip("/"); self.timeout=timeout
        self.max_pdf_bytes=max_pdf_bytes; self._busy=False; self._closing=False
        self._queue=queue.Queue(); self._documents=[]; self._poll=False
        root.title("Krith — Local PDF Assistant (Deterministic Demo)")
        root.geometry("920x720"); root.minsize(680,520); root.protocol("WM_DELETE_WINDOW",self.close)
        frame=ttk.Frame(root,padding=14); frame.pack(fill="both",expand=True)
        self.banner=tk.StringVar(value="Connecting to local PDF_ONLY service…")
        ttk.Label(frame,textvariable=self.banner,wraplength=860).pack(anchor="w")
        self.health=tk.StringVar(value="Connecting to local PDF_ONLY service…")
        ttk.Label(frame,textvariable=self.health,wraplength=860).pack(anchor="w",pady=(4,10))
        toolbar=ttk.Frame(frame); toolbar.pack(fill="x")
        self.document=ttk.Combobox(toolbar,state="readonly"); self.document.pack(side="left",fill="x",expand=True)
        self.add_button=ttk.Button(toolbar,text="Add PDF",command=self.add_pdf); self.add_button.pack(side="left",padx=4)
        self.remove_button=ttk.Button(toolbar,text="Remove",command=self.remove_selected); self.remove_button.pack(side="left")
        self.progress=ttk.Progressbar(frame,mode="indeterminate"); self.progress.pack(fill="x",pady=8)
        ttk.Label(frame,text="Question").pack(anchor="w")
        self.question=tk.Text(frame,height=4,wrap="word"); self.question.pack(fill="x",pady=4)
        row=ttk.Frame(frame); row.pack(fill="x")
        self.ask_button=ttk.Button(row,text="Ask Krith",command=self.ask); self.ask_button.pack(side="right")
        self.status=tk.StringVar(value="Checking backend…"); ttk.Label(frame,textvariable=self.status,wraplength=860).pack(anchor="w",pady=8)
        ttk.Label(frame,text="Answer and citations").pack(anchor="w")
        self.answer=tk.Text(frame,wrap="word",state="disabled"); self.answer.pack(fill="both",expand=True,pady=4)
        self._start_worker(self._refresh_documents)

    def _start_worker(self, callback, *args):
        if self._busy or self._closing: return
        self._busy=True; self.add_button.configure(state="disabled"); self.ask_button.configure(state="disabled")
        self.remove_button.configure(state="disabled"); self.progress.start(12)
        try: threading.Thread(target=callback,args=args,daemon=True,name="krith-local-api").start()
        except RuntimeError: self._finish("Could not start local request worker.","")
        self._schedule()

    def _call(self,path,*,method="GET",data=None,content_type="application/json",timeout=None):
        request=Request(self.api_base+path,data=data,headers={"Accept":"application/json","Content-Type":content_type} if data is not None else {"Accept":"application/json"},method=method)
        with _open_local(request,timeout or self.timeout) as response: return json.loads(response.read().decode("utf-8"))

    def _refresh_documents(self):
        try:
            health=self._call("/health",timeout=5)
            if health.get("ready") is not True or health.get("network_policy")!="PDF_ONLY": raise RuntimeError("Local service is not ready in PDF_ONLY mode.")
            mode=health.get("generation_mode")
            if not ((mode=="DETERMINISTIC_DEMO" and health.get("ollama_enabled") is False)
                    or (mode=="PDF_AUDITED_OLLAMA" and health.get("ollama_enabled") is True)):
                raise RuntimeError("Local service profile is not recognized; no fallback was attempted.")
            listing=self._call("/documents",timeout=10)
            docs=validate_documents(listing)
            label=("DETERMINISTIC DEMO — retrieved excerpt only; not an AI answer"
                   if mode=="DETERMINISTIC_DEMO" else "LOCAL MODEL MODE — answers require verified PDF evidence and audit")
            self._queue.put((self._render_documents,(docs,"Local backend ready | PDF_ONLY",label)))
        except Exception as exc: self._queue.put((self._finish,(f"Backend unavailable: {type(exc).__name__}","")))

    def add_pdf(self):
        if self._busy or self._closing: return
        path=filedialog.askopenfilename(title="Add a PDF to Krith",filetypes=[("PDF files","*.pdf")])
        if not path: return
        self._start_worker(self._import_pdf,Path(path))

    def _import_pdf(self,path:Path):
        try:
            if path.suffix.casefold()!=".pdf": raise ValueError("Choose a PDF file.")
            size=path.stat().st_size
            if size<=0 or size>self.max_pdf_bytes: raise ValueError("PDF is empty or exceeds the 25 MB desktop limit.")
            data=path.read_bytes()
            if not data.startswith(b"%PDF-"): raise ValueError("Selected file content is not a PDF.")
            payload=self._call("/documents/import?filename="+quote(path.name),method="POST",data=data,content_type="application/pdf")
            docs=validate_documents(self._call("/documents"))
            message="PDF already indexed." if payload.get("duplicate") else "PDF indexed locally."
            self._queue.put((self._render_documents,(docs,message)))
        except HTTPError as exc: self._queue.put((self._finish,(self._http_message(exc.code,"PDF import"),"")))
        except (TimeoutError,URLError,OSError) as exc: self._queue.put((self._finish,(f"Local backend unavailable during import ({type(exc).__name__}).","")))
        except Exception as exc: self._queue.put((self._finish,(f"PDF import failed: {type(exc).__name__}: {exc}","")))

    def remove_selected(self):
        if self._busy or self._closing: return
        doc=self._selected()
        if not doc: return
        self._start_worker(self._remove_document,doc["document_id"])

    def _remove_document(self,doc_id):
        try:
            self._call("/documents/"+doc_id,method="DELETE")
            docs=validate_documents(self._call("/documents"))
            self._queue.put((self._render_documents,(docs,"Document removed from Krith's local library.")))
        except Exception as exc: self._queue.put((self._finish,(f"Document removal failed: {type(exc).__name__}","")))

    def _selected(self):
        i=self.document.current()
        return self._documents[i] if 0<=i<len(self._documents) else None

    def ask(self):
        question=self.question.get("1.0","end").strip(); doc=self._selected()
        if self._busy or self._closing: return
        if not question: self.status.set("Enter a question about the selected PDF."); return
        if not doc: self.status.set("Add or select an indexed PDF first."); return
        self._start_worker(self._ask_request,question,doc["document_id"])

    def _ask_request(self,question,doc_id):
        try:
            payload=self._call("/ask",method="POST",data=json.dumps({"question":question,"document_id":doc_id}).encode("utf-8"))
            self._queue.put((self._render_answer,(validate_ask(payload),)))
        except HTTPError as exc: self._queue.put((self._finish,(self._http_message(exc.code,"question"),"")))
        except (TimeoutError,URLError,OSError) as exc: self._queue.put((self._finish,(f"Local backend unavailable or timed out ({type(exc).__name__}).","")))
        except Exception as exc: self._queue.put((self._finish,(f"Question failed safely: {type(exc).__name__}","")))

    @staticmethod
    def _http_message(code,operation):
        if code==503:return "Local backend or configured model is unavailable."
        if code==413:return "PDF exceeds the configured import size limit."
        if code==422:return f"Krith rejected the {operation} or PDF input."
        if code==404:return "Selected document is no longer available. Refresh the library."
        return f"Local Krith request failed (HTTP {code})."

    def _render_documents(self,docs,message,banner=None):
        self._documents=docs; self.document["values"]=[f"{d['file_name']} — {d['document_id'][:8]}" for d in docs]
        if docs: self.document.current(0)
        else: self.document.set("")
        if banner is not None:self.banner.set(banner)
        self._finish(message,"")

    def _render_answer(self,payload):
        if payload["accepted"] is not True:
            self._finish("Krith rejected this response; answer hidden.",""); return
        sources="\n\nCitations:\n"+"\n".join(f"• {x['source']}, page {x['page']}" for x in payload["pdf_sources"]) if payload["pdf_sources"] else ""
        label=("DETERMINISTIC DEMO — not generated or semantically audited by an LLM"
               if payload["generation_mode"]=="DETERMINISTIC_DEMO"
               else f"Status: {payload['status']}")
        if not payload["pdf_evidence_sufficient"]: label="Krith abstained: no retrieved PDF evidence."
        self._finish(label,payload["answer"]+sources)

    def _finish(self,status,text):
        if self._closing:return
        self.progress.stop(); self.status.set(status); self.answer.configure(state="normal"); self.answer.delete("1.0","end"); self.answer.insert("1.0",text); self.answer.configure(state="disabled")
        self._busy=False; self.add_button.configure(state="normal"); self.ask_button.configure(state="normal"); self.remove_button.configure(state="normal")

    def _schedule(self):
        if not self._closing and not self._poll:
            self._poll=True; self.root.after(50,self._poll_queue)

    def _poll_queue(self):
        self._poll=False
        while not self._closing:
            try: fn,args=self._queue.get_nowait()
            except queue.Empty:break
            fn(*args)
        if self._busy:self._schedule()

    def close(self):
        self._closing=True
        try:self.progress.stop()
        except tk.TclError:pass
        self.root.destroy()


def run_ui():
    root=tk.Tk(); KrithDesktop(root); root.mainloop()


if __name__=="__main__": run_ui()
