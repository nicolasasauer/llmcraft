//! `ui` startet die Desktop-App, `install-shortcut` legt Verknüpfungen an.
//!
//! Die App (`llmcraft`, unter Windows `llmcraft.exe`) liegt neben der CLI,
//! so wie `cargo build` beide ablegt.

use crate::ui;
use anyhow::{Context, Result, bail};
use llmc_l10n::{fp, t};
use std::path::PathBuf;
use std::process::{Command, Stdio};

const APP: &str = if cfg!(windows) { "llmcraft.exe" } else { "llmcraft" };

/// Pfad der Desktop-App neben der laufenden CLI.
pub fn app_path() -> Result<PathBuf> {
    let me = std::env::current_exe().with_context(|| t("the path of this program cannot be determined"))?;
    let dir = me.parent().with_context(|| t("the folder of this program cannot be determined"))?;
    let app = dir.join(APP);
    if !app.is_file() {
        bail!(
            "{}",
            fp(
                "{app} was not found next to {folder} – build it first with `cargo build --release -p llmc-app`",
                &[("app", APP), ("folder", &dir.display().to_string())]
            )
        );
    }
    Ok(app)
}

/// Startet die App losgelöst vom Terminal und kehrt sofort zurück.
pub fn run_ui(json: bool) -> Result<i32> {
    let app = app_path()?;
    let mut cmd = Command::new(&app);
    cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP: kein Konsolenfenster, Strg+C im Terminal beendet die App nicht.
        cmd.creation_flags(0x0000_0008 | 0x0000_0200);
    }
    let child = cmd.spawn().with_context(|| fp("{app} cannot be started", &[("app", &app.display().to_string())]))?;
    if json {
        ui::print_json(&serde_json::json!({ "started": app, "pid": child.id() }))?;
    } else {
        println!("{} {}", ui::green(t("LLM Craft started:")), app.display());
    }
    Ok(0)
}

pub fn install_shortcut(remove: bool, desktop: bool, start_menu: bool, json: bool) -> Result<i32> {
    let app = app_path()?;
    if cfg!(debug_assertions) || app.components().any(|c| c.as_os_str() == "debug") {
        eprintln!("{}", ui::yellow(t("Note: the shortcut points to a debug build; use `cargo build --release` for everyday use.")));
    }
    let done = platform::shortcuts(&app, remove, desktop, start_menu)?;
    if json {
        ui::print_json(&serde_json::json!({ "removed": remove, "paths": done }))?;
    } else if done.is_empty() {
        println!("{}", t("Nothing to do."));
    } else {
        for p in &done {
            let verb = if remove { t("removed:") } else { t("created:") };
            println!("{} {}", ui::green(verb), p.display());
        }
    }
    Ok(0)
}

#[cfg(windows)]
mod platform {
    use anyhow::{Context, Result, bail};
    use std::path::{Path, PathBuf};
    use std::process::Command;

    /// Ordner über PowerShell, damit umgeleitete Ordner (OneDrive-Desktop) stimmen.
    fn special_folder(name: &str) -> Result<PathBuf> {
        let out = Command::new("powershell")
            .args(["-NoProfile", "-NonInteractive", "-Command", &format!("[Environment]::GetFolderPath('{name}')")])
            .output()
            .context("PowerShell was not found")?;
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if s.is_empty() {
            bail!("the folder {name} cannot be determined");
        }
        Ok(PathBuf::from(s))
    }

    /// Legt eine .lnk über WScript.Shell an. Pfade gehen als Umgebungsvariablen
    /// hinein, nicht in den Skripttext.
    fn create_lnk(lnk: &Path, target: &Path) -> Result<()> {
        let script = "$s = (New-Object -ComObject WScript.Shell).CreateShortcut($env:LLMC_LNK); \
                      $s.TargetPath = $env:LLMC_TARGET; \
                      $s.WorkingDirectory = Split-Path -Parent $env:LLMC_TARGET; \
                      $s.IconLocation = \"$env:LLMC_TARGET,0\"; \
                      $s.Description = 'LLM Craft – lokale Sprachmodelle'; \
                      $s.Save()";
        let status = Command::new("powershell")
            .args(["-NoProfile", "-NonInteractive", "-Command", script])
            .env("LLMC_LNK", lnk)
            .env("LLMC_TARGET", target)
            .status()
            .context("PowerShell was not found")?;
        if !status.success() {
            bail!("the shortcut {} could not be created", lnk.display());
        }
        Ok(())
    }

    pub fn shortcuts(app: &Path, remove: bool, desktop: bool, start_menu: bool) -> Result<Vec<PathBuf>> {
        let mut places = Vec::new();
        if desktop {
            places.push(special_folder("Desktop")?.join("LLM Craft.lnk"));
        }
        if start_menu {
            places.push(special_folder("Programs")?.join("LLM Craft.lnk"));
        }
        let mut done = Vec::new();
        for lnk in places {
            if remove {
                if lnk.exists() {
                    std::fs::remove_file(&lnk).with_context(|| format!("{} cannot be deleted", lnk.display()))?;
                    done.push(lnk);
                }
            } else {
                create_lnk(&lnk, app)?;
                done.push(lnk);
            }
        }
        Ok(done)
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
mod platform {
    use anyhow::{Context, Result};
    use std::path::{Path, PathBuf};

    /// Das App-Icon (der Papagei) in den Größen des hicolor-Themas.
    const ICONS: [(&str, &[u8]); 4] = [
        ("32x32", include_bytes!("../../../assets/app-icon/hicolor/32x32/apps/llmcraft.png")),
        ("64x64", include_bytes!("../../../assets/app-icon/hicolor/64x64/apps/llmcraft.png")),
        ("128x128", include_bytes!("../../../assets/app-icon/hicolor/128x128/apps/llmcraft.png")),
        ("256x256", include_bytes!("../../../assets/app-icon/hicolor/256x256/apps/llmcraft.png")),
    ];

    /// Ein Eintrag nach freedesktop.org: erscheint im Anwendungsmenü. Die App
    /// meldet sich unter Wayland und X11 als `llmcraft`, so ordnet das Dock das
    /// Fenster dem Eintrag zu.
    pub fn shortcuts(app: &Path, remove: bool, desktop: bool, start_menu: bool) -> Result<Vec<PathBuf>> {
        let entry = format!(
            "[Desktop Entry]\nType=Application\nName=LLM Craft\nComment=Local language models\nComment[de]=Lokale Sprachmodelle\nExec=\"{}\"\nIcon=llmcraft\nStartupWMClass=llmcraft\nTerminal=false\nCategories=Development;Utility;\n",
            app.display()
        );
        let data = dirs::data_dir().context("the data folder is missing")?;
        for (size, png) in ICONS {
            let p = data.join("icons/hicolor").join(size).join("apps/llmcraft.png");
            if remove {
                let _ = std::fs::remove_file(&p);
            } else {
                if let Some(parent) = p.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(&p, png)?;
            }
        }
        let mut places = Vec::new();
        if start_menu {
            places.push(dirs::data_dir().context("the data folder is missing")?.join("applications").join("llmcraft.desktop"));
        }
        if desktop && let Some(d) = dirs::desktop_dir() {
            places.push(d.join("llmcraft.desktop"));
        }
        let mut done = Vec::new();
        for p in places {
            if remove {
                if p.exists() {
                    std::fs::remove_file(&p)?;
                    done.push(p);
                }
            } else {
                if let Some(parent) = p.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(&p, &entry)?;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755))?;
                }
                done.push(p);
            }
        }
        Ok(done)
    }
}

#[cfg(target_os = "macos")]
mod platform {
    use anyhow::{Result, bail};
    use std::path::{Path, PathBuf};

    pub fn shortcuts(_app: &Path, _remove: bool, _desktop: bool, _start_menu: bool) -> Result<Vec<PathBuf>> {
        bail!("there is no app bundle on macOS yet; `llmcraft-cli ui` starts the app")
    }
}
