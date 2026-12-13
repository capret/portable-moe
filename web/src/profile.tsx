import { fmt, gi, type Profile, type StageTimes } from "./lib/api";

type Reading = [string, (t: StageTimes) => number | undefined];
const host: Reading[] = [
  ["Embeddings", (t) => t.embedding_ms],
  ["Routing", (t) => t.routing_ms],
  ["CPU experts", (t) => t.cpu_expert_ms],
  ["Upload preparation", (t) => t.staging_ms],
  ["Recording", (t) => t.recording_ms],
  ["Queue submission", (t) => t.submit_ms],
  ["Wait and readback", (t) => t.wait_and_map_ms],
  ["CPU selection", (t) => t.selection_ms],
];
const gpu: Reading[] = [
  ["Mixing and router", (t) => t.gpu?.mixing_and_router_ms],
  ["Recurrent layers", (t) => t.gpu?.recurrent_ms],
  ["Full attention", (t) => t.gpu?.full_attention_ms],
  ["Routed experts", (t) => t.gpu?.routed_experts_ms],
  ["Shared expert and sum", (t) => t.gpu?.shared_and_combine_ms],
  ["Output head", (t) => t.gpu?.head_ms],
];

function Measurements({
  name,
  data,
  rows,
}: {
  name: string;
  data: Profile;
  rows: Reading[];
}) {
  const phases = [data.prefill, data.decode];
  const max = Math.max(
    0.01,
    ...phases.flatMap((t) => rows.map(([, get]) => get(t) ?? 0)),
  );
  return (
    <table className="stage-table">
      <thead>
        <tr>
          <th>{name} · ms</th>
          <th>Prefill</th>
          <th>Decode</th>
        </tr>
      </thead>
      <tbody>
        {rows.map(([label, get]) => (
          <tr key={label}>
            <td>{label}</td>
            {phases.map((t, i) => {
              const value = get(t);
              return (
                <td key={i}>
                  <span style={{ width: (100 * (value ?? 0)) / max + "%" }} />
                  {fmt(value, 2)}
                </td>
              );
            })}
          </tr>
        ))}
      </tbody>
    </table>
  );
}
export function RequestProfile({
  data,
  neuralDraft,
}: {
  data: Profile;
  neuralDraft?: boolean;
}) {
  const p = data.prefill,
    d = data.decode;
  return (
    <div className="stage-profile">
      <p className="subtle">
        Tokenization took {fmt(data.tokenize_ms, 2)} ms. GPU work overlaps host
        waits. Read the tables separately.
        {neuralDraft && " The tables cover target passes. Decode speed includes drafting and recurrent state updates."}
      </p>
      <table className="stage-table">
        <thead>
          <tr>
            <th>Work</th>
            <th>Prefill</th>
            <th>Decode</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Batches</td>
            <td>{fmt(p.batches)}</td>
            <td>{fmt(d.batches)}</td>
          </tr>
          <tr>
            <td>Routing waits</td>
            <td>{fmt(p.route_readbacks)}</td>
            <td>{fmt(d.route_readbacks)}</td>
          </tr>
          {d.result_readbacks != null && (
            <tr>
              <td title="Includes cache feedback on intermediate GPU-routed prompt chunks">Result readbacks</td>
              <td>{fmt(p.result_readbacks)}</td>
              <td>{fmt(d.result_readbacks)}</td>
            </tr>
          )}
          {p.prompt_fences != null && (
            <tr title="Synchronization for progress and cancellation on long GPU-routed prompts">
              <td>Progress waits</td>
              <td>{fmt(p.prompt_fences)}</td>
              <td>—</td>
            </tr>
          )}
          {d.gpu_fills != null && (
            <tr>
              <td>GPU cache fills</td>
              <td>{fmt(p.gpu_fills)}</td>
              <td>{fmt(d.gpu_fills)}</td>
            </tr>
          )}
          {d.gpu_verify_batches != null && (
            <tr title="Prompt chunks and verification windows with GPU routing on one or more layers">
              <td>GPU-routed batches</td>
              <td>{p.gpu_prompt_batches == null ? "—" : fmt(p.gpu_prompt_batches)}</td>
              <td>{fmt(d.gpu_verify_batches)}</td>
            </tr>
          )}
          {d.gpu_verify_rows != null && (
            <tr title="Decode rows include anchor tokens and rejected proposals">
              <td>Rows in those batches</td>
              <td>{p.gpu_prompt_rows == null ? "—" : fmt(p.gpu_prompt_rows)}</td>
              <td>{fmt(d.gpu_verify_rows)}</td>
            </tr>
          )}
          <tr>
            <td>Expert weights</td>
            <td>{gi(p.uploaded_bytes)}</td>
            <td>{gi(d.uploaded_bytes)}</td>
          </tr>
          {!!d.cpu_experts && (
            <tr>
              <td>CPU results · KiB</td>
              <td>—</td>
              <td>{fmt((d.cpu_result_bytes ?? 0) / 1024)}</td>
            </tr>
          )}
          <tr>
            <td>Readback · KiB</td>
            <td>{fmt(p.readback_bytes / 1024, 2)}</td>
            <td>{fmt(d.readback_bytes / 1024, 2)}</td>
          </tr>
        </tbody>
      </table>
      <Measurements name="Host" data={data} rows={host} />
      {p.gpu || d.gpu ? (
        <Measurements name="GPU" data={data} rows={gpu} />
      ) : (
        <p className="subtle">No GPU timestamps available.</p>
      )}
    </div>
  );
}
