use ndarray::{Array1, Zip};
use ndarray_npy::{read_npy, write_npy};
use netflix_prize::cfnade::{CfNadeConfig, CfNadeModel};
use netflix_prize::{Dataset, MaskedDataset, Regressor, gen_preds_parallel};

fn main() {
    netflix_prize::suppress_progress();
    let phase = std::env::args().nth(1).expect("trainx or fulltrain required");
    let query = match phase.as_str() {
        "trainx" => "probex",
        "fulltrain" => "qual",
        _ => panic!("unknown phase"),
    };
    let train = Dataset::load(&phase, "rtg", "preds_new");
    let held = Dataset::load(query, "rtg", "preds_new");
    if query == "qual" {
        assert!(held.raw_ratings.iter().all(|&rating| rating == 0));
    }
    let config = CfNadeConfig {
        n_hidden: 320,
        rank: 96,
        n_epochs: 95,
        ..CfNadeConfig::default()
    };
    let model = CfNadeModel::new(&train, &MaskedDataset::from(&held), config);
    assert_eq!(model.resumed_epoch(), 95);
    let expected: Array1<f32> =
        read_npy(format!("reference/cfnade-96.{query}.npy")).unwrap();
    let replay = gen_preds_parallel(&model, &held);
    assert_eq!(expected.len(), held.n_ratings);
    Zip::from(&expected).and(&replay).for_each(|&a, &b| {
        assert_eq!(a.to_bits(), b.to_bits(), "saved prediction replay differs");
    });
    println!("Verified all {} {query} predictions bit for bit", expected.len());
    drop((held, expected, replay));

    let predictions = gen_preds_parallel(&model, &train);
    assert!(predictions.iter().all(|value| value.is_finite()));
    let path = format!("preds_new/cfnade-96.{phase}.partial.npy");
    write_npy(&path, &predictions).unwrap();
    std::fs::File::open(&path).unwrap().sync_all().unwrap();
    println!("Exported all {} {phase} training predictions", predictions.len());
}
