//! Turns on a shared GPU, through the machine's `gpuq` daemon if one answers on `GPUQ_ADDR`
//! (127.0.0.1:47474 by default).
//!
//! The daemon lends the GPU in slots of at most 15 s, and kills a program still using it at the
//! end of its slot. A run without a window takes a slot before it touches the GPU. Between frames,
//! when the slot is nearly over, it waits for the GPU to finish, gives the slot back and queues for
//! the next one. Timed runs (`LF_TIMING`) take exclusive slots, others shared ones.
//!
//! Without a daemon, nothing changes. Once a daemon has answered, a run never goes on without a
//! slot.

use bevy::{
    prelude::*,
    render::{
        Extract, ExtractSchedule, RenderApp, render_resource::PollType, renderer::RenderDevice,
    },
};
use std::{
    io::{self, BufRead, BufReader, Read, Write},
    net::TcpStream,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use crate::{animation::Frame, settings::Settings};

/// Time left in a slot at which a run hands it back: a few slow frames, and the GPU finishing.
const MARGIN: Duration = Duration::from_millis(3000);

/// How many times to ask for a slot before giving up.
const ATTEMPTS: u32 = 20;

/// The run's place in the queue. The slot is handed back when the last clone is dropped.
#[derive(Resource, Clone)]
pub struct GpuQueue(Arc<Mutex<Turn>>);

struct Turn {
    client: Client,
    /// `None` only while waiting for the next one.
    slot: Option<Slot>,
}

/// How to ask the daemon for slots.
struct Client {
    address: String,
    /// Names the run in the daemon's queue.
    label: String,
    exclusive: bool,
    debug: bool,
}

/// The GPU, until dropped or for `length` from `start`.
struct Slot {
    address: String,
    token: String,
    /// The request's stream: the slot is held while it is open.
    _stream: BufReader<TcpStream>,
    start: Instant,
    length: Duration,
}

impl Slot {
    fn time_left(&self) -> Duration {
        self.length.saturating_sub(self.start.elapsed())
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        // Closing the stream frees the slot too, if this fails.
        let _ = post(&self.address, &format!("/done?token={}", self.token));
    }
}

impl GpuQueue {
    /// Waits for a slot, if the run captures and this machine has a daemon.
    pub fn join(settings: &Settings) -> Option<Self> {
        let capture = settings.capture.as_ref()?;
        // Inside `gpuq run`, the enclosing slot is this run's.
        if std::env::var_os("GPUQ_SLOT_DEADLINE").is_some() {
            return None;
        }
        let client = Client {
            address: std::env::var("GPUQ_ADDR").unwrap_or_else(|_| "127.0.0.1:47474".into()),
            label: format!("lens flare {}", capture.tag)
                .replace(|c: char| !c.is_ascii_alphanumeric(), "+"),
            exclusive: settings.timing,
            debug: capture.gpuq_debug,
        };
        // No daemon: run unqueued. Only this first connection can tell.
        let stream = TcpStream::connect(&client.address).ok()?;
        let slot = client.wait_for_slot(Some(stream));
        Some(Self(Arc::new(Mutex::new(Turn {
            client,
            slot: Some(slot),
        }))))
    }

    /// Has the app take turns between its frames. An app that doesn't render won't use the GPU, so
    /// the slot is handed back at once and this returns `None`.
    pub fn add_to(self, app: &mut App) -> Option<Self> {
        app.get_sub_app_mut(RenderApp)?
            .add_systems(ExtractSchedule, take_turns);
        app.insert_resource(self.clone());
        Some(self)
    }
}

impl Client {
    fn log(&self, message: std::fmt::Arguments) {
        if self.debug {
            eprintln!("gpuq {message}");
        }
    }

    /// Asks for a slot until there is one, first on `stream` if given.
    ///
    /// # Panics
    ///
    /// Panics if the daemon refuses, or gives no slot in [`ATTEMPTS`] tries.
    fn wait_for_slot(&self, mut stream: Option<TcpStream>) -> Slot {
        for _ in 0..ATTEMPTS {
            let stream = match stream.take() {
                Some(stream) => Ok(stream),
                None => TcpStream::connect(&self.address),
            };
            match stream.and_then(|stream| self.request(stream)) {
                Ok(Some(slot)) => return slot,
                // A grant acknowledged too late: queue again.
                Ok(None) => {}
                Err(error) => {
                    self.log(format_args!("error: {error}"));
                    std::thread::sleep(Duration::from_secs(1));
                }
            }
        }
        panic!("gpuq: no slot after {ATTEMPTS} attempts");
    }

    /// Queues for a slot and waits for it. Returns `None` if the grant was missed.
    fn request(&self, mut stream: TcpStream) -> io::Result<Option<Slot>> {
        write!(
            stream,
            "POST /request?pid={}&label={}&exclusive={} HTTP/1.1\r\nHost: {}\r\nContent-Length: 0\r\n\r\n",
            std::process::id(),
            self.label,
            u8::from(self.exclusive),
            self.address
        )?;
        let mut reader = BufReader::new(stream);
        let mut event = String::new();
        let mut line = String::new();
        loop {
            line.clear();
            if reader.read_line(&mut line)? == 0 {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
            let line = line.trim();
            self.log(format_args!("< {line}"));
            assert!(
                !line.starts_with("HTTP/") || line.contains(" 200 "),
                "gpuq refused the request: {line}"
            );
            if let Some(name) = line.strip_prefix("event:") {
                event = name.trim().into();
            } else if let Some(data) = line.strip_prefix("data:") {
                match event.as_str() {
                    "grant" => return self.accept(data, reader),
                    "missed" => return Ok(None),
                    _ => {}
                }
            }
        }
    }

    /// Acknowledges a grant. Returns `None` if that was too late.
    fn accept(&self, grant: &str, stream: BufReader<TcpStream>) -> io::Result<Option<Slot>> {
        let token = json_field(grant, "token").unwrap_or_default().to_string();
        let (code, body) = post(&self.address, &format!("/ack?token={token}"))?;
        if code != 200 {
            self.log(format_args!("ack {code}: {body}"));
            return Ok(None);
        }
        let ms = json_field(&body, "slot_ms")
            .and_then(|ms| ms.parse().ok())
            .unwrap_or(15_000);
        Ok(Some(Slot {
            address: self.address.clone(),
            token,
            _stream: stream,
            start: Instant::now(),
            length: Duration::from_millis(ms),
        }))
    }
}

/// Posts a request with no body. Returns the response's code and body.
fn post(address: &str, path: &str) -> io::Result<(u32, String)> {
    let mut stream = TcpStream::connect(address)?;
    write!(
        stream,
        "POST {path} HTTP/1.1\r\nHost: {address}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
    )?;
    let mut response = String::new();
    stream.read_to_string(&mut response)?;
    let code = response
        .split(' ')
        .nth(1)
        .and_then(|code| code.parse().ok())
        .unwrap_or(0);
    let body = response
        .split_once("\r\n\r\n")
        .map_or("", |(_, body)| body)
        .into();
    Ok((code, body))
}

/// The value of a field in a flat JSON object, without its quotes.
fn json_field<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let (_, rest) = json.split_once(&format!("\"{key}\":"))?;
    let rest = rest.trim_start().trim_start_matches('"');
    let end = rest.find(['"', ',', '}']).unwrap_or(rest.len());
    Some(&rest[..end])
}

/// Between frames: near the end of the slot, lets the GPU finish, hands the slot back and waits
/// for the next one.
///
/// Runs in [`ExtractSchedule`], when the render thread has submitted the last frame and hasn't
/// started the next.
fn take_turns(
    queue: Extract<Res<GpuQueue>>,
    frame: Extract<Res<Frame>>,
    device: Res<RenderDevice>,
    mut started: Local<bool>,
) {
    let mut turn = queue.0.lock().unwrap();
    // Loading (shader compiles, kernels) has frames that take seconds. Once it's done, start the
    // scene's frames on a fresh slot, so none of those lands at a slot's end.
    let fresh = frame.scene_frame().is_some() && !std::mem::replace(&mut *started, true);
    let left = turn.slot.as_ref().map_or(Duration::ZERO, Slot::time_left);
    turn.client
        .log(format_args!("frame, {:.2} s left", left.as_secs_f32()));
    if left > MARGIN && !fresh {
        return;
    }
    turn.client.log(format_args!("handing back"));
    let _ = device.poll(PollType::wait_indefinitely());
    turn.slot = None;
    turn.slot = Some(turn.client.wait_for_slot(None));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_json_fields() {
        let json = r#"{"token":"ab12","slot_ms": 15000}"#;
        assert_eq!(json_field(json, "token"), Some("ab12"));
        assert_eq!(json_field(json, "slot_ms"), Some("15000"));
        assert_eq!(json_field(json, "missing"), None);
    }
}
