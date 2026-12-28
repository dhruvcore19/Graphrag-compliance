import { useRef, useState } from 'react'
import {
  AlertCircle,
  ArrowRight,
  CheckCircle2,
  ExternalLink,
  GitBranch,
  Loader2,
  UploadCloud,
} from 'lucide-react'
import { formatFileSize, shortDocName, uploadContract } from '../api'
import type { UploadResponse } from '../types'

const MAX_BYTES = 20 * 1024 * 1024

interface UploadContractCardProps {
  onUploaded: (res: UploadResponse) => void
  onInspectPdf: (docName: string) => void
  onAskAboutDoc: (docName: string) => void
  onViewGraph: (docName: string) => void
}

export function UploadContractCard({
  onUploaded,
  onInspectPdf,
  onAskAboutDoc,
  onViewGraph,
}: UploadContractCardProps) {
  const inputRef = useRef<HTMLInputElement | null>(null)
  const [dragging, setDragging] = useState(false)
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [extractGraph, setExtractGraph] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [stage, setStage] = useState<'validating' | 'indexing' | 'graph'>('validating')
  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<UploadResponse | null>(null)

  const acceptFile = (file: File | null | undefined) => {
    setError(null)
    setResult(null)
    if (!file) return
    if (!file.name.toLowerCase().endsWith('.pdf')) {
      setError('Only .pdf files are supported.')
      setSelectedFile(null)
      return
    }
    if (file.size > MAX_BYTES) {
      setError('File exceeds the 20 MB upload limit.')
      setSelectedFile(null)
      return
    }
    setSelectedFile(file)
  }

  const handleUpload = async () => {
    if (!selectedFile || uploading) return
    setUploading(true)
    setError(null)
    setResult(null)
    setStage('validating')

    const t1 = window.setTimeout(() => setStage('indexing'), 450)
    const t2 = extractGraph
      ? window.setTimeout(() => setStage('graph'), 1800)
      : undefined

    try {
      const res = await uploadContract(selectedFile, extractGraph)
      setResult(res)
      setSelectedFile(null)
      if (inputRef.current) inputRef.current.value = ''
      onUploaded(res)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Upload failed.')
    } finally {
      window.clearTimeout(t1)
      if (t2) window.clearTimeout(t2)
      setUploading(false)
    }
  }

  const stageLabel =
    stage === 'validating'
      ? 'Validating PDF…'
      : stage === 'indexing'
        ? 'Chunking & indexing in Qdrant…'
        : 'Extracting Neo4j knowledge graph…'

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault()
        setDragging(true)
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault()
        setDragging(false)
        acceptFile(e.dataTransfer.files?.[0])
      }}
      className={`flex flex-col justify-between gap-4 rounded-[20px] border-2 border-dashed p-6 transition ${
        dragging
          ? 'border-[#B8893B] bg-[#FFEEDA]/45'
          : 'border-[#D8D2C5] bg-[#FAF8F4]/90 hover:border-[#B8893B]'
      }`}
    >
      <input
        ref={inputRef}
        type="file"
        accept=".pdf,application/pdf"
        className="hidden"
        onChange={(e) => acceptFile(e.target.files?.[0])}
      />

      {/* Header / Drop Trigger */}
      <button
        type="button"
        onClick={() => inputRef.current?.click()}
        disabled={uploading}
        className="flex cursor-pointer flex-col items-center justify-center gap-2 rounded-2xl px-3 py-4 text-center disabled:cursor-not-allowed disabled:opacity-60"
      >
        <span className="flex h-11 w-11 items-center justify-center rounded-xl bg-[#FFEEDA] text-[#432C00]">
          {uploading ? (
            <Loader2 className="h-5 w-5 animate-spin" />
          ) : (
            <UploadCloud className="h-5 w-5" />
          )}
        </span>
        <span className="font-editorial text-[24px] leading-tight text-[#141A2B]">
          Add contract PDF
        </span>
        <span className="text-xs text-[#4F586B]">
          {selectedFile
            ? `${selectedFile.name} · ${formatFileSize(selectedFile.size / 1024)}`
            : 'Drop a text-based PDF (max 20 MB) or click to browse'}
        </span>
      </button>

      {/* Controls */}
      <div className="flex flex-col gap-3 border-t border-[#E8E4DA] pt-3">
        <label className="flex cursor-pointer items-start gap-2.5 text-left">
          <input
            type="checkbox"
            checked={extractGraph}
            disabled={uploading}
            onChange={(e) => setExtractGraph(e.target.checked)}
            className="mt-0.5 h-4 w-4 rounded border-[#D8D2C5] accent-[#7E5708]"
          />
          <span className="flex flex-col">
            <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#141A2B]">
              <GitBranch className="h-3 w-3 text-[#8A6420]" />
              Extract Knowledge Graph (Neo4j)
            </span>
            <span className="text-[11px] leading-snug text-[#6F7787]">
              Uses Gemini to extract entities &amp; relationships; takes longer than
              vector-only indexing.
            </span>
          </span>
        </label>

        {uploading && (
          <div className="flex items-center gap-2 rounded-xl border border-[#B8893B]/35 bg-[#FFEEDA]/60 px-3 py-2 font-tech text-[11px] text-[#432C00]">
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
            <span>{stageLabel}</span>
          </div>
        )}

        {error && (
          <div className="flex items-start gap-2 rounded-xl border border-[#C4623F]/40 bg-[#FCEEE8] px-3 py-2 text-xs text-[#5C210E]">
            <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {result && (
          <div className="flex flex-col gap-2 rounded-xl border border-[#0F8F6B]/30 bg-[#E6F7F1] p-3 text-xs text-[#003828]">
            <div className="flex items-center gap-1.5 font-semibold">
              <CheckCircle2 className="h-3.5 w-3.5" />
              <span>Indexed {shortDocName(result.doc_name)}</span>
            </div>
            <div className="font-tech text-[11px] opacity-85">
              {result.pages} page{result.pages === 1 ? '' : 's'} · {result.chunk_count}{' '}
              chunks
              {result.graph_edges_added > 0
                ? ` · +${result.graph_nodes_added} nodes / +${result.graph_edges_added} edges`
                : ''}
            </div>
            {result.graph_error && (
              <div className="rounded-lg bg-[#FCEEE8] px-2 py-1 text-[11px] text-[#5C210E]">
                Graph extraction note: {result.graph_error}
              </div>
            )}
            <div className="flex flex-wrap gap-1.5 pt-1">
              <button
                type="button"
                onClick={() => onInspectPdf(result.doc_name)}
                className="inline-flex cursor-pointer items-center gap-1 rounded-full border border-[#0F8F6B]/40 bg-white px-2.5 py-1 text-[11px] font-medium text-[#003828] hover:border-[#0F8F6B]"
              >
                <ExternalLink className="h-3 w-3" />
                Inspect PDF
              </button>
              <button
                type="button"
                onClick={() => onAskAboutDoc(result.doc_name)}
                className="inline-flex cursor-pointer items-center gap-1 rounded-full bg-[#7E5708] px-2.5 py-1 text-[11px] font-medium text-white hover:bg-[#6a4906]"
              >
                Ask about contract
                <ArrowRight className="h-3 w-3" />
              </button>
              {result.graph_edges_added > 0 && (
                <button
                  type="button"
                  onClick={() => onViewGraph(result.doc_name)}
                  className="inline-flex cursor-pointer items-center gap-1 rounded-full border border-[#1F6FEB]/40 bg-white px-2.5 py-1 text-[11px] font-medium text-[#002D6D] hover:border-[#1F6FEB]"
                >
                  View Graph
                </button>
              )}
            </div>
          </div>
        )}

        <button
          type="button"
          disabled={!selectedFile || uploading}
          onClick={() => void handleUpload()}
          className="inline-flex w-full cursor-pointer items-center justify-center gap-1.5 rounded-full bg-[#7E5708] px-4 py-2 text-xs font-semibold text-white transition hover:bg-[#6a4906] disabled:cursor-not-allowed disabled:opacity-45"
        >
          {uploading ? (
            <>
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
              Uploading…
            </>
          ) : (
            <>
              <UploadCloud className="h-3.5 w-3.5" />
              {selectedFile ? 'Index Contract PDF' : 'Select PDF to Upload'}
            </>
          )}
        </button>
      </div>
    </div>
  )
}
