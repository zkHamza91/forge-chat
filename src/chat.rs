use crate::model::ChatModel;
use anyhow::Result;

pub fn generate_reply(
    model: &mut ChatModel,
    history: &mut Vec<(String, String)>,
    input: &str,
) -> Result<String> {
    history.push(("user".into(), input.into()));

    let prompt = history
        .iter()
        .map(|(role, msg)| format!("{}: {}", role, msg))
        .collect::<Vec<_>>()
        .join("\n");

    let response = model.generate(&prompt)?;
    history.push(("assistant".into(), response.clone()));
    Ok(response)
}
