//! Reads request bodies up to a size limit, and lets a client whose request is
//! refused finish sending it.

use axum::{
    body::Body,
    http::{HeaderMap, header},
};
use http_body_util::BodyExt;
use std::time::Duration;

const UNREAD_BYTES: usize = 16 << 20;
const UNREAD_TIME: Duration = Duration::from_secs(10);

/// Returns `None` when the body is over `limit` bytes or breaks off.
pub(crate) async fn read(mut body: Body, limit: usize) -> Option<Vec<u8>> {
    let mut kept = Vec::new();
    while let Some(frame) = body.frame().await {
        let Ok(data) = frame.ok()?.into_data() else {
            continue;
        };
        if data.len() > limit - kept.len() {
            discard(body);
            return None;
        }
        kept.extend_from_slice(&data);
    }
    Some(kept)
}

/// Refuses a request on its headers alone.
pub(crate) fn refuse(headers: &HeaderMap, body: Body) {
    // This client is still waiting to be told whether to send the body.
    if !headers.contains_key(header::EXPECT) {
        discard(body);
    }
}

/// hyper closes the connection as soon as it has answered, unless something
/// still reads the body. A client that is mid-upload would then hit a broken
/// pipe and never see the answer.
fn discard(mut body: Body) {
    tokio::spawn(tokio::time::timeout(UNREAD_TIME, async move {
        let mut unread = 0;
        while let Some(Ok(frame)) = body.frame().await {
            unread += frame.data_ref().map_or(0, |data| data.len());
            if unread > UNREAD_BYTES {
                break;
            }
        }
    }));
}
