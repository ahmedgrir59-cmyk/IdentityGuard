"""Safe local/offline enrollment helpers for isolated Team command recordings."""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import secrets
import time
from uuid import uuid4
import zipfile

import numpy as np
import soundfile as sf

from .store import DATA, ISOLATED_COMMAND_WORDS, list_users

MAX_AUDIO_BYTES = 5 * 1024 * 1024
MAX_PACKAGE_BYTES = 80 * 1024 * 1024
MAX_PACKAGE_MEMBERS = 20
MIN_AUDIO_SECONDS = 0.30
MAX_AUDIO_SECONDS = 4.0
MIN_AUDIO_RMS = 0.004


def validate_isolated_word_audio(audio_bytes: bytes) -> dict:
    """Validate a short WAV clip and return quality metadata without retaining it."""
    if not isinstance(audio_bytes, (bytes, bytearray)) or not audio_bytes:
        raise ValueError("Recording is empty.")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise ValueError("Recording exceeds the 5 MB limit.")
    try:
        audio, sample_rate = sf.read(BytesIO(audio_bytes), dtype="float32", always_2d=True)
    except Exception as exc:
        raise ValueError("Upload a valid WAV recording.") from exc
    if sample_rate < 8000 or sample_rate > 48000:
        raise ValueError("WAV sample rate must be between 8 kHz and 48 kHz.")
    if audio.shape[1] not in (1, 2) or not len(audio):
        raise ValueError("WAV must contain one or two audio channels.")
    duration = len(audio) / float(sample_rate)
    if duration < MIN_AUDIO_SECONDS or duration > MAX_AUDIO_SECONDS:
        raise ValueError("Record one isolated word between 0.30 and 4.00 seconds.")
    if not np.isfinite(audio).all():
        raise ValueError("Recording contains invalid audio values.")
    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    if rms < MIN_AUDIO_RMS or peak < 0.01:
        raise ValueError("Recording is silent or too quiet. Please retry closer to the microphone.")
    if peak > 1.0:
        raise ValueError("Recording contains invalid clipped samples.")
    return {
        "duration_seconds": round(duration, 3),
        "sample_rate": int(sample_rate),
        "channels": int(audio.shape[1]),
        "rms": round(rms, 6),
        "peak": round(peak, 6),
        "bytes": len(audio_bytes),
    }


def _registry_read(path: Path) -> dict:
    if not path.exists():
        return {"version": 1, "invitations": []}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Local invitation registry is unreadable; no enrollment was imported.") from exc
    if raw.get("version") != 1 or not isinstance(raw.get("invitations"), list):
        raise ValueError("Local invitation registry has an unsupported format.")
    return raw


def _registry_write(path: Path, registry: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def _collector_html(invite_doc: dict) -> str:
    # Self-contained page: no network libraries, analytics, or external calls.
    return r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>IdentityGuard Offline Word Recording</title><style>body{font:16px system-ui;max-width:760px;margin:2rem auto;padding:0 1rem;color:#142231}button,select{font:inherit;padding:.7rem;margin:.3rem}button{background:#154f73;color:white;border:0;border-radius:7px}button:disabled{opacity:.5}article{background:#f1f6f8;padding:1rem;border-radius:10px}#status{white-space:pre-wrap}</style>
<h1>IdentityGuard — Offline word collection</h1><article><b>Private biometric data.</b> This page works locally and makes no network requests. Keep the invitation and recordings private. Record only the word shown, in a quiet room. Do not say a sentence.</article>
<p>Destination identity: <b id="who"></b>. Choose a one-time invitation and record its exact word.</p><label><input id="consent" type="checkbox"> I consent to record and submit these voice samples for local IdentityGuard command testing.</label><br><select id="invite"></select><button id="start" disabled>Start recording</button><button id="stop" disabled>Stop</button><p id="status">Confirm consent before enabling recording. Allow microphone access when prompted.</p><input id="file" type="file" accept="audio/*" disabled><audio id="preview" controls></audio><p id="duration"></p><button id="keep" disabled>Add reviewed clip</button><button id="export" disabled>Export recording ZIP</button><ol id="clips"></ol>
<script>
let pack=__EMBEDDED_INVITES__,recorded=null,stream=null,recorder=null,clips=[];const $=x=>document.getElementById(x);
function syncConsent(){$('start').disabled=!$('consent').checked;$('file').disabled=!$('consent').checked;$('export').disabled=!$('consent').checked||!clips.length}function load(){$('who').textContent=pack.identity_name+' ('+pack.identity_id+')';for(const i of pack.invitations){const o=document.createElement('option');o.value=i.invitation_id;o.textContent=i.command_word+' · session '+i.session_number+' · sample '+i.sample_index;$('invite').append(o)}$('consent').onchange=syncConsent}
function pcmWav(input){return new Promise(async(resolve,reject)=>{try{const ctx=new AudioContext();const decoded=await ctx.decodeAudioData(await input.arrayBuffer());const ratio=16000/decoded.sampleRate;const outLength=Math.ceil(decoded.length*ratio);const offline=new OfflineAudioContext(1,outLength,16000);const src=offline.createBufferSource();src.buffer=decoded;src.connect(offline.destination);src.start();const b=await offline.startRendering();const pcm=b.getChannelData(0);const buf=new ArrayBuffer(44+pcm.length*2),v=new DataView(buf);function s(o,t){for(let k=0;k<t.length;k++)v.setUint8(o+k,t.charCodeAt(k))}s(0,'RIFF');v.setUint32(4,36+pcm.length*2,true);s(8,'WAVE');s(12,'fmt ');v.setUint32(16,16,true);v.setUint16(20,1,true);v.setUint16(22,1,true);v.setUint32(24,16000,true);v.setUint32(28,32000,true);v.setUint16(32,2,true);v.setUint16(34,16,true);s(36,'data');v.setUint32(40,pcm.length*2,true);let sum=0,peak=0;for(let i=0;i<pcm.length;i++){const z=Math.max(-1,Math.min(1,pcm[i]));sum+=z*z;peak=Math.max(peak,Math.abs(z));v.setInt16(44+i*2,z<0?z*32768:z*32767,true)}const sec=pcm.length/16000,rms=Math.sqrt(sum/pcm.length);if(sec<.3||sec>4||rms<.004||peak<.01)throw Error('Clip must be audible and last 0.30–4 seconds. Retry.');resolve(new Blob([buf],{type:'audio/wav'}));await ctx.close()}catch(e){reject(e)}})}
async function prepare(blob){try{recorded=await pcmWav(blob);$('preview').src=URL.createObjectURL(recorded);$('duration').textContent='Ready for review: '+(recorded.size/1024).toFixed(0)+' KB WAV at 16 kHz. Play it back before adding.';$('keep').disabled=false;$('status').textContent='Listen to the clip. Keep it only if it contains exactly the displayed word.'}catch(e){recorded=null;$('keep').disabled=true;$('status').textContent=e.message}}
$('start').onclick=async()=>{if(!$('consent').checked)return;try{stream=await navigator.mediaDevices.getUserMedia({audio:true});recorder=new MediaRecorder(stream);const chunks=[];recorder.ondataavailable=e=>chunks.push(e.data);recorder.onstop=()=>{stream.getTracks().forEach(t=>t.stop());prepare(new Blob(chunks,{type:recorder.mimeType}))};recorder.start();$('start').disabled=true;$('stop').disabled=false;$('status').textContent='Recording… say the single displayed word once, then press Stop.';setTimeout(()=>{if(recorder&&recorder.state!=='inactive')$('stop').click()},4500)}catch(e){$('status').textContent='Microphone unavailable. Use the audio-file chooser below; it is converted locally to WAV.'}};
$('stop').onclick=()=>{if(recorder&&recorder.state!=='inactive')recorder.stop();$('start').disabled=!$('consent').checked;$('stop').disabled=true};$('file').onchange=e=>{if(!$('consent').checked){$('status').textContent='Confirm consent before choosing a recording.';return}if(e.target.files[0]){if(e.target.files[0].size>5*1024*1024){$('status').textContent='Audio file exceeds 5 MB. Choose a shorter recording.';return}prepare(e.target.files[0])}};
$('keep').onclick=async()=>{const i=pack.invitations.find(x=>x.invitation_id===$('invite').value);if(!i||!recorded||!$('consent').checked)return;const buf=await recorded.arrayBuffer();let crc=0xffffffff;for(const c of new Uint8Array(buf)){crc^=c;for(let k=0;k<8;k++)crc=(crc>>>1)^((crc&1)?0xedb88320:0)}crc=(crc^0xffffffff)>>>0;clips=clips.filter(x=>x.invitation_id!==i.invitation_id);clips.push({...i,bytes:new Uint8Array(buf),crc});$('clips').innerHTML=clips.map(x=>'<li>'+x.command_word+' · session '+x.session_number+' · sample '+x.sample_index+'</li>').join('');syncConsent();$('status').textContent='Clip added locally. Listen before export; each invitation accepts one clip.';$('keep').disabled=true;recorded=null};
function crc32(data){let c=0xffffffff;for(const b of data){c^=b;for(let i=0;i<8;i++)c=(c>>>1)^((c&1)?0xedb88320:0)}return(c^0xffffffff)>>>0}function zip(files){const enc=new TextEncoder(),parts=[],central=[];let offset=0;const u16=(v)=>{const a=new Uint8Array(2);new DataView(a.buffer).setUint16(0,v,true);return a},u32=(v)=>{const a=new Uint8Array(4);new DataView(a.buffer).setUint32(0,v>>>0,true);return a};for(const f of files){const name=enc.encode(f.name),data=f.data,crc=f.crc??crc32(data);const h=[u32(0x04034b50),u16(20),u16(0),u16(0),u16(0),u16(0),u32(crc),u32(data.length),u32(data.length),u16(name.length),u16(0),name,data];parts.push(...h);const c=[u32(0x02014b50),u16(20),u16(20),u16(0),u16(0),u16(0),u16(0),u32(crc),u32(data.length),u32(data.length),u16(name.length),u16(0),u16(0),u16(0),u16(0),u32(0),u32(offset),name];central.push(...c);offset+=h.reduce((n,x)=>n+x.length,0)}const centralLen=central.reduce((n,x)=>n+x.length,0);parts.push(...central,u32(0x06054b50),u16(0),u16(0),u16(files.length),u16(files.length),u32(centralLen),u32(offset),u16(0));return new Blob(parts,{type:'application/zip'})}
$('export').onclick=()=>{if(!$('consent').checked||!clips.length)return;const records=clips.map((x,n)=>({invitation_id:x.invitation_id,token:x.token,identity_id:x.identity_id,command:x.command,recording_session_id:x.recording_session_id,sample_index:x.sample_index,file:'recordings/'+x.invitation_id+'.wav'}));const m=new TextEncoder().encode(JSON.stringify({version:1,consent_confirmed:true,recordings:records},null,2));const files=[{name:'manifest.json',data:m},{name:'README.txt',data:new TextEncoder().encode('Private biometric recordings. Transfer this ZIP privately to the project owner. Do not upload publicly.')},...clips.map(x=>({name:'recordings/'+x.invitation_id+'.wav',data:x.bytes,crc:x.crc}))];const a=document.createElement('a');a.href=URL.createObjectURL(zip(files));a.download='identityguard_command_recordings.zip';a.click();$('status').textContent='Exported locally. Transfer the ZIP privately. Keep recordings private.'};load();
</script></html>'''


def issue_offline_package(admin_identity: str, recipient_identity: str, *,
                          registry_path: str | Path | None = None,
                          now: float | None = None,
                          expires_in_seconds: int = 30 * 24 * 3600) -> tuple[bytes, dict]:
    """Create one-time invites; caller must first authenticate the active Admin session."""
    users = list_users()
    if users.get(admin_identity, {}).get("role") != "Admin":
        raise ValueError("Only a currently verified registered Admin can issue collection invitations.")
    if recipient_identity not in users:
        raise ValueError("Choose an existing registered Team identity.")
    if expires_in_seconds < 60 or expires_in_seconds > 30 * 24 * 3600:
        raise ValueError("Invitation expiry must be between one minute and 30 days.")
    timestamp = float(time.time() if now is None else now)
    registry_file = Path(registry_path) if registry_path else DATA / "command_enrollment_invites.json"
    registry = _registry_read(registry_file)
    for previous in registry["invitations"]:
        if (previous.get("identity_id") == recipient_identity
                and previous.get("redeemed_at") is None):
            previous["revoked"] = True
    expiry = timestamp + expires_in_seconds
    pack_id = uuid4().hex
    session_ids = [f"{pack_id[:10]}_session_{index:02d}" for index in range(1, 6)]
    invitations, stored = [], []
    for session_number, session_id in enumerate(session_ids, start=1):
        for command in ISOLATED_COMMAND_WORDS:
            invitation_id = uuid4().hex
            raw_token = secrets.token_urlsafe(32)
            public = {
                "invitation_id": invitation_id,
                "token": raw_token,
                "identity_id": recipient_identity,
                "command": command,
                "command_word": ISOLATED_COMMAND_WORDS[command],
                "sample_index": session_number,
                "session_number": session_number,
                "recording_session_id": session_id,
            }
            invitations.append(public)
            stored.append({
                "invitation_id": invitation_id,
                "token_sha256": sha256(raw_token.encode("utf-8")).hexdigest(),
                "identity_id": recipient_identity,
                "command": command,
                "sample_index": session_number,
                "recording_session_id": session_id,
                "issued_by": admin_identity,
                "issued_at": timestamp,
                "expires_at": expiry,
                "redeemed_at": None,
                "revoked": False,
                "package_id": pack_id,
            })
    registry["invitations"].extend(stored)
    _registry_write(registry_file, registry)
    invite_doc = {
        "version": 1,
        "package_id": pack_id,
        "identity_id": recipient_identity,
        "identity_name": (
            "Person_E (Person_E)" if recipient_identity == "person_e_01"
            else str(users[recipient_identity].get("name", recipient_identity)).strip().title()
        ),
        "expires_at_utc": datetime.fromtimestamp(expiry, timezone.utc).isoformat(),
        "instructions": "Record only the exact isolated command word shown. Each invitation is one-time. Record sessions separately.",
        "invitations": invitations,
    }
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        collector = _collector_html(invite_doc).replace(
            "__EMBEDDED_INVITES__",
            json.dumps(invite_doc, ensure_ascii=False).replace("<", "\\u003c")
        )
        archive.writestr("offline_recorder.html", collector)
        archive.writestr("invites.json", json.dumps(invite_doc, indent=2, ensure_ascii=False))
        archive.writestr("README.txt", (
            "IdentityGuard private offline command collection\n\n"
            "1. Keep this package private; it contains one-time recording tokens.\n"
            "2. Extract all files to one folder and open offline_recorder.html in a modern browser.\n"
            "3. Record each displayed word alone, once per invitation, then listen and add the clip.\n"
            "4. Export identityguard_command_recordings.zip and transfer it privately to the project owner.\n"
            "5. Do not publish this package or the resulting recordings. Tokens expire within 30 days.\n"
            "6. The participant must explicitly consent to recording and submission in the page.\n"
            "7. The owner must review each clip and verify its speaker before it counts as enrollment.\n"
        ))
    return buffer.getvalue(), {"recordings": len(invitations), "sessions": 5,
                               "identity_id": recipient_identity, "expires_at": expiry,
                               "package_id": pack_id}


def inspect_submission(package_bytes: bytes, *, registry_path: str | Path | None = None,
                       now: float | None = None) -> list[dict]:
    """Validate archive structure, invitation scope, expiry, size and WAV quality."""
    if not package_bytes or len(package_bytes) > MAX_PACKAGE_BYTES:
        raise ValueError("Submission ZIP is empty or exceeds the 80 MB limit.")
    registry_file = Path(registry_path) if registry_path else DATA / "command_enrollment_invites.json"
    registry = _registry_read(registry_file)
    stored_by_id = {row["invitation_id"]: row for row in registry["invitations"]}
    timestamp = float(time.time() if now is None else now)
    try:
        archive = zipfile.ZipFile(BytesIO(package_bytes))
    except (zipfile.BadZipFile, OSError) as exc:
        raise ValueError("Upload a valid offline recording ZIP.") from exc
    with archive:
        infos = archive.infolist()
        if len(infos) > MAX_PACKAGE_MEMBERS:
            raise ValueError("Submission has too many files.")
        if sum(info.file_size for info in infos) > MAX_PACKAGE_BYTES:
            raise ValueError("Uncompressed submission exceeds the 80 MB limit.")
        file_map = {}
        for info in infos:
            path = PurePosixPath(info.filename)
            if path.is_absolute() or ".." in path.parts or "\\" in info.filename:
                raise ValueError("Submission contains an unsafe file path.")
            if info.is_dir():
                continue
            if info.filename in file_map:
                raise ValueError("Submission contains duplicate archive paths.")
            if info.file_size > MAX_AUDIO_BYTES and info.filename.lower().endswith(".wav"):
                raise ValueError("A recording exceeds the 5 MB limit.")
            file_map[info.filename] = archive.read(info)
    if "manifest.json" not in file_map:
        raise ValueError("Submission is missing manifest.json.")
    try:
        manifest = json.loads(file_map["manifest.json"])
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError("Submission manifest is invalid.") from exc
    if manifest.get("consent_confirmed") is not True:
        raise ValueError("Submission requires explicit recording consent from the speaker.")
    recordings = manifest.get("recordings") if manifest.get("version") == 1 else None
    if not isinstance(recordings, list) or not recordings or len(recordings) > 15:
        raise ValueError("Manifest must contain between 1 and 15 recordings.")
    output, seen, seen_audio = [], set(), set()
    for row in recordings:
        try:
            invite_id = str(row["invitation_id"])
            token = str(row["token"])
            relative_file = str(row["file"])
            path = PurePosixPath(relative_file)
            if path.is_absolute() or ".." in path.parts or "\\" in relative_file:
                raise ValueError("Submission contains an unsafe audio path.")
            if path.suffix.lower() != ".wav":
                raise ValueError("Command recordings must be WAV files.")
            if invite_id in seen:
                raise ValueError("The same one-time invitation appears more than once.")
            seen.add(invite_id)
            stored = stored_by_id.get(invite_id)
            if not stored:
                raise ValueError("Invitation is unknown to this project.")
            if sha256(token.encode("utf-8")).hexdigest() != stored["token_sha256"]:
                raise ValueError("Invitation token does not match its issued identity and word.")
            if stored.get("revoked") or stored.get("redeemed_at") is not None:
                raise ValueError("Invitation was already used or revoked.")
            if stored["expires_at"] <= timestamp:
                raise ValueError("An invitation has expired; request a new package from the Admin.")
            for key in ("identity_id", "command", "sample_index", "recording_session_id"):
                if row.get(key) != stored[key]:
                    raise ValueError("Manifest identity, word, or recording session was changed.")
            audio_bytes = file_map.get(relative_file)
            if not audio_bytes:
                raise ValueError("Submission is missing a WAV recording.")
            quality = validate_isolated_word_audio(audio_bytes)
            audio_digest = sha256(audio_bytes).hexdigest()
            if audio_digest in seen_audio:
                raise ValueError("Duplicate audio bytes cannot count as independent recordings.")
            seen_audio.add(audio_digest)
            output.append({**stored, "token": token, "audio_bytes": audio_bytes,
                           "consent_confirmed": True,
                           "quality": quality,
                           "sha256": audio_digest,
                           "file": relative_file})
        except KeyError as exc:
            raise ValueError("Submission manifest is missing required fields.") from exc
    return output


def redeem_submission(rows: list[dict], *, reviewed_ids: set[str],
                      registry_path: str | Path | None = None,
                      now: float | None = None,
                      mark_redeemed: bool = True) -> list[dict]:
    """Validate invitation scope and review; optionally mark tokens spent."""
    expected = {row["invitation_id"] for row in rows}
    if not expected or len(expected) != len(rows) or set(reviewed_ids) != expected:
        raise ValueError("An Admin must listen to and confirm the exact isolated word in every clip.")
    if any(row.get("consent_confirmed") is not True for row in rows):
        raise ValueError("Every recording must include explicit speaker consent.")
    registry_file = Path(registry_path) if registry_path else DATA / "command_enrollment_invites.json"
    registry = _registry_read(registry_file)
    by_id = {row["invitation_id"]: row for row in registry["invitations"]}
    timestamp = float(time.time() if now is None else now)
    for sample in rows:
        stored = by_id.get(sample["invitation_id"])
        if (stored is None or stored.get("revoked") or stored.get("redeemed_at") is not None
                or stored["expires_at"] <= timestamp
                or sha256(str(sample.get("token", "")).encode("utf-8")).hexdigest()
                != stored["token_sha256"]
                or sample.get("token_sha256") != stored["token_sha256"]
                or any(sample.get(key) != stored.get(key) for key in (
                    "identity_id", "command", "sample_index", "recording_session_id"
                ))):
            raise ValueError("Invitation expired, revoked, or already redeemed; nothing was enrolled.")
    if mark_redeemed:
        for sample in rows:
            by_id[sample["invitation_id"]]["redeemed_at"] = timestamp
        _registry_write(registry_file, registry)
    return rows

