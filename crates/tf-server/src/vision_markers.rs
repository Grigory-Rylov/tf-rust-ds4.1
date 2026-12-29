//! Vision parsing accepts only added-token markers, which request provenance can exclude from matching.

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Video {
    pub video_token: u32,
    pub group_open: u32,
    pub group_close: u32,
    pub markers: Vec<u32>,
    pub time_first: Option<u32>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Vision {
    pub image_token: u32,
    pub markers: Vec<u32>,
    pub wrap: Option<Vec<u32>>,
    pub video: Option<Video>,
}

/// The first unsafe marker, including wrappers and optional video timestamps.
pub fn first_unsafe(is_added: impl Fn(u32) -> bool, vision: &Vision) -> Option<u32> {
    if !is_added(vision.image_token) {
        return Some(vision.image_token);
    }
    for &id in &vision.markers {
        if !is_added(id) {
            return Some(id);
        }
    }
    if let Some(ids) = &vision.wrap {
        for &id in ids {
            if !is_added(id) {
                return Some(id);
            }
        }
    }
    if let Some(video) = &vision.video {
        if !is_added(video.video_token) {
            return Some(video.video_token);
        }
        if !is_added(video.group_open) {
            return Some(video.group_open);
        }
        if !is_added(video.group_close) {
            return Some(video.group_close);
        }
        for &id in &video.markers {
            if !is_added(id) {
                return Some(id);
            }
        }
        if let Some(id) = video.time_first {
            if !is_added(id) {
                return Some(id);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vision() -> Vision {
        Vision {
            image_token: 1,
            markers: vec![2, 3],
            wrap: Some(vec![4]),
            video: Some(Video {
                video_token: 5,
                group_open: 6,
                group_close: 7,
                markers: vec![8],
                time_first: Some(9),
            }),
        }
    }

    #[test]
    fn first_unsafe_reports_each_marker_in_order() {
        assert_eq!(first_unsafe(|_| true, &vision()), None);
        for bad in 1..=9 {
            let v = vision();
            assert_eq!(first_unsafe(|id| id != bad, &v), Some(bad));
        }
    }

    #[test]
    fn missing_time_first_is_not_a_marker() {
        let mut v = vision();
        v.video.as_mut().unwrap().time_first = None;
        assert_eq!(first_unsafe(|id| id != 9, &v), None);
    }
}
