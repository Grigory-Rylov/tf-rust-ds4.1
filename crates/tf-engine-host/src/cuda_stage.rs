//! CUDA stage option validation, layer-range selection and plan building for the model orchestrator.
//! Mirrors `cuda_stage.zig`.

use tf_config::Config;

use crate::environment::{self, Env, EnvError, ProcessEnv};
use crate::image_opts;
use crate::pack::Pack;
use crate::plan::{self, Plan, PlanError};
use crate::stage_range::{self, Range, Rank, FRONT_END, MAX_CONTEXT, MAX_WINDOW};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CudaStageError {
    UnsupportedCudaStage,
    StageNeedsPagedKv,
    Environment(EnvError),
    Plan(PlanError),
}

impl From<EnvError> for CudaStageError {
    fn from(e: EnvError) -> Self {
        CudaStageError::Environment(e)
    }
}

impl From<PlanError> for CudaStageError {
    fn from(e: PlanError) -> Self {
        CudaStageError::Plan(e)
    }
}

pub type Result<T> = std::result::Result<T, CudaStageError>;

/// The subset of `cuda_model.Options` the stage helpers read.
#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    pub drafts: bool,
    pub prefill_rows: u32,
    pub own_prefill: bool,
    pub layers: Option<Vec<u32>>,
    pub prompt_cache_gib: Option<f64>,
    pub stage_rank: Option<Rank>,
    pub front_stage: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            drafts: true,
            prefill_rows: 16,
            own_prefill: true,
            layers: None,
            prompt_cache_gib: None,
            stage_rank: None,
            front_stage: false,
        }
    }
}

/// TF_DSV41_FRONT_STAGE=1: follower (or front server) opens layers 0..31 without head/DSpark.
pub fn front_stage_env<E: Env + ?Sized>(get: &E) -> std::result::Result<bool, EnvError> {
    let raw = get.get("TF_DSV41_FRONT_STAGE");
    environment::value_bool("TF_DSV41_FRONT_STAGE", raw.as_deref(), false)
}

/// TF_DSV41_LAYERS=<lo>-<hi>: load and run only that backbone prefix (null: every layer).
pub fn layers_env<E: Env + ?Sized>(get: &E) -> std::result::Result<Option<Vec<u32>>, EnvError> {
    let raw = get.get("TF_DSV41_LAYERS");
    let Some((lo, hi)) = environment::range("TF_DSV41_LAYERS", raw.as_deref())? else {
        return Ok(None);
    };
    Ok(Some((lo..=hi).collect()))
}

/// TF_DSV41_OWN_PREFILL=0: prompts as 16-row decode windows (every rank must agree).
pub fn own_prefill_env<E: Env + ?Sized>(get: &E) -> std::result::Result<bool, EnvError> {
    let raw = get.get("TF_DSV41_OWN_PREFILL");
    environment::value_bool("TF_DSV41_OWN_PREFILL", raw.as_deref(), true)
}

pub fn is_staged(o: &Options) -> bool {
    o.stage_rank.is_some() || o.front_stage
}

pub fn validate_options(o: &Options) -> Result<()> {
    if let Some(which) = o.stage_rank {
        if which == Rank::Studio
            || o.front_stage
            || o.drafts
            || o.own_prefill
            || o.layers.is_some()
            || o.prompt_cache_gib.is_some()
            || o.prefill_rows == 0
            || o.prefill_rows > MAX_WINDOW
        {
            return Err(CudaStageError::UnsupportedCudaStage);
        }
    }
    if o.front_stage
        && (o.drafts
            || o.layers.is_some()
            || o.prefill_rows == 0
            || o.prefill_rows > MAX_WINDOW)
    {
        return Err(CudaStageError::UnsupportedCudaStage);
    }
    Ok(())
}

pub fn validate_tp(o: &Options, rank: u32, world: u32) -> Result<()> {
    if o.stage_rank.is_some() && (rank != 0 || world != 1) {
        return Err(CudaStageError::UnsupportedCudaStage);
    }
    Ok(())
}

pub fn backbone_layers(cfg: &Config, o: &Options) -> Vec<u32> {
    if let Some(ls) = &o.layers {
        return ls.clone();
    }
    let range = if let Some(which) = o.stage_rank {
        stage_range::RANGES[which.index()]
    } else if o.front_stage {
        Range {
            first: 0,
            end: FRONT_END,
        }
    } else {
        Range {
            first: 0,
            end: cfg.layers,
        }
    };
    (range.first..range.end).collect()
}

pub fn build_plan<E: Env + ?Sized>(
    cfg: &Config,
    pack: &Pack,
    rank: u32,
    world: u32,
    blocks: &[u32],
    o: &Options,
    float_linear: bool,
    get: &E,
) -> Result<Plan> {
    if let Some(which) = o.stage_rank {
        return Ok(plan::build_stage(cfg, pack, which)?);
    }
    if o.front_stage {
        return Ok(plan::build_front_tp(cfg, pack, rank, world, float_linear)?);
    }
    let vision = image_opts::from_env(get)?;
    Ok(plan::build(
        cfg,
        pack,
        plan::Options {
            rank,
            world,
            blocks: Some(blocks.to_vec()),
            top: true,
            dspark: o.drafts,
            float_linear,
            image_bias: vision.bias,
            ..Default::default()
        },
    )?)
}

pub fn build_plan_from_env(
    cfg: &Config,
    pack: &Pack,
    rank: u32,
    world: u32,
    blocks: &[u32],
    o: &Options,
    float_linear: bool,
) -> Result<Plan> {
    build_plan(
        cfg,
        pack,
        rank,
        world,
        blocks,
        o,
        float_linear,
        &ProcessEnv,
    )
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ForwardStageConfig {
    pub layers: Vec<u32>,
    pub stage_rank: Option<Rank>,
    pub front_stage: bool,
    pub graphs_default: bool,
}

pub fn configure_forward(f: &mut ForwardStageConfig, backbone: &[u32], o: &Options) {
    f.layers = backbone.to_vec();
    f.stage_rank = o.stage_rank;
    f.front_stage = o.front_stage;
    if o.front_stage {
        f.graphs_default = true;
    }
}

pub fn validate_runtime(o: &Options, slots: u32, limit: i64, has_kv: bool) -> Result<()> {
    if is_staged(o) && (slots != 1 || limit < 1 || limit > MAX_CONTEXT as i64) {
        return Err(CudaStageError::UnsupportedCudaStage);
    }
    if (o.stage_rank == Some(Rank::SparkB) || o.front_stage) && !has_kv {
        return Err(CudaStageError::StageNeedsPagedKv);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env<'a>(map: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |name| {
            map.iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| (*v).to_string())
        }
    }

    #[test]
    fn stage_option_validation_matches_the_reference_matrix() {
        let good_stage = Options {
            stage_rank: Some(Rank::SparkA),
            drafts: false,
            own_prefill: false,
            ..Options::default()
        };
        validate_options(&good_stage).unwrap();
        validate_tp(&good_stage, 0, 1).unwrap();
        assert_eq!(
            validate_tp(&good_stage, 1, 1),
            Err(CudaStageError::UnsupportedCudaStage)
        );
        for bad in [
            Options {
                stage_rank: Some(Rank::Studio),
                ..good_stage.clone()
            },
            Options {
                front_stage: true,
                ..good_stage.clone()
            },
            Options {
                drafts: true,
                ..good_stage.clone()
            },
            Options {
                layers: Some(vec![0]),
                ..good_stage.clone()
            },
            Options {
                prefill_rows: 0,
                ..good_stage.clone()
            },
            Options {
                prefill_rows: MAX_WINDOW + 1,
                ..good_stage
            },
        ] {
            assert_eq!(validate_options(&bad), Err(CudaStageError::UnsupportedCudaStage));
        }
        let front = Options {
            front_stage: true,
            drafts: false,
            ..Options::default()
        };
        validate_options(&front).unwrap();
        assert_eq!(
            validate_runtime(&front, 2, 4096, true),
            Err(CudaStageError::UnsupportedCudaStage)
        );
        assert_eq!(
            validate_runtime(&front, 1, 4096, false),
            Err(CudaStageError::StageNeedsPagedKv)
        );
        validate_runtime(&front, 1, 4096, true).unwrap();
    }

    #[test]
    fn env_readers_and_backbone_ranges_follow_the_stage_settings() {
        let cfg = Config::default();
        assert!(!front_stage_env(&env(&[])).unwrap());
        assert!(front_stage_env(&env(&[("TF_DSV41_FRONT_STAGE", "1")])).unwrap());
        assert_eq!(
            layers_env(&env(&[("TF_DSV41_LAYERS", "3-5")])).unwrap(),
            Some(vec![3, 4, 5])
        );
        assert_eq!(layers_env(&env(&[])).unwrap(), None);
        assert!(layers_env(&env(&[("TF_DSV41_LAYERS", "5-3")])).is_err());
        assert!(own_prefill_env(&env(&[])).unwrap());
        assert!(!own_prefill_env(&env(&[("TF_DSV41_OWN_PREFILL", "0")])).unwrap());

        let o = Options::default();
        assert_eq!(backbone_layers(&cfg, &o), (0..cfg.layers).collect::<Vec<_>>());
        let mut stage = o.clone();
        stage.stage_rank = Some(Rank::SparkA);
        assert_eq!(backbone_layers(&cfg, &stage), (0..14).collect::<Vec<_>>());
        stage.stage_rank = Some(Rank::SparkB);
        assert_eq!(backbone_layers(&cfg, &stage), (14..32).collect::<Vec<_>>());
        stage.stage_rank = Some(Rank::Studio);
        assert_eq!(backbone_layers(&cfg, &stage), (32..40).collect::<Vec<_>>());
        let front = Options {
            front_stage: true,
            ..Options::default()
        };
        assert_eq!(backbone_layers(&cfg, &front), (0..32).collect::<Vec<_>>());
        let explicit = Options {
            layers: Some(vec![2, 4]),
            ..Options::default()
        };
        assert_eq!(backbone_layers(&cfg, &explicit), vec![2, 4]);

        let mut f = ForwardStageConfig::default();
        configure_forward(&mut f, &[1, 2], &front);
        assert_eq!(f.layers, vec![1, 2]);
        assert!(f.front_stage && f.graphs_default);
        assert_eq!(f.stage_rank, None);
    }

    #[test]
    fn build_plan_dispatches_stage_front_and_full_paths() {
        let cfg = Config::default();
        let pack = Pack::new();
        let empty_env = env(&[]);
        let full = Options::default();
        assert!(matches!(
            build_plan(&cfg, &pack, 0, 2, &[0], &full, false, &empty_env),
            Err(CudaStageError::Plan(_))
        ));

        let studio = Options {
            stage_rank: Some(Rank::Studio),
            ..Options::default()
        };
        assert_eq!(
            build_plan(&cfg, &pack, 0, 2, &[0], &studio, false, &empty_env),
            Err(CudaStageError::Plan(PlanError::UnsupportedCudaStage))
        );

        let front = Options {
            front_stage: true,
            drafts: false,
            ..Options::default()
        };
        assert!(matches!(
            build_plan(&cfg, &pack, 0, 2, &[0], &front, false, &empty_env),
            Err(CudaStageError::Plan(_))
        ));
    }
}
