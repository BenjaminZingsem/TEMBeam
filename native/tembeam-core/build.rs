use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn run_cuda_command(command: &mut Command, nvcc: &Path, action: &str) {
    let output = command.output().unwrap_or_else(|error| {
        panic!(
            "failed to invoke CUDA compiler `{}` for {action}: {error}. Install the CUDA toolkit and ensure nvcc is available",
            nvcc.display()
        )
    });
    if !output.status.success() {
        panic!(
            "CUDA {action} failed\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

fn main() {
    println!("cargo:rerun-if-changed=cuda/uniform_boris.cu");
    println!("cargo:rerun-if-changed=cuda/glaser.cu");
    println!("cargo:rerun-if-changed=cuda/map.cu");
    println!("cargo:rerun-if-changed=cuda/static_fields.cu");
    println!("cargo:rerun-if-changed=cuda/static_fields_v2.cu");
    println!("cargo:rerun-if-changed=cuda/direct_coulomb.cu");
    println!("cargo:rerun-if-changed=cuda/direct_coulomb_static_contract.cuh");
    println!("cargo:rerun-if-changed=cuda/coulomb_failure_record.cuh");
    println!("cargo:rerun-if-changed=cuda/static_failure_record.cuh");
    println!("cargo:rerun-if-changed=cuda/weighted_point_coulomb.cu");
    println!("cargo:rerun-if-changed=cuda/electric_phasor_map.cu");
    println!("cargo:rerun-if-changed=cuda/electric_phasor_map_contract.cuh");
    println!("cargo:rerun-if-changed=cuda/time_transport_v1_contract.cuh");
    println!("cargo:rerun-if-changed=cuda/time_transport_v1_impl.cuh");
    println!("cargo:rerun-if-changed=cuda/time_partition_v1_contract.cuh");
    println!("cargo:rerun-if-changed=cuda/time_partition_v1_impl.cuh");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=TEMBEAM_CUDA_ARCHS");

    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo did not set OUT_DIR"));
    let cuda_path = env::var_os("CUDA_PATH").map(PathBuf::from);
    let nvcc = cuda_path
        .as_ref()
        .map(|path| {
            path.join("bin")
                .join(if cfg!(windows) { "nvcc.exe" } else { "nvcc" })
        })
        .filter(|path| path.is_file())
        .unwrap_or_else(|| PathBuf::from(if cfg!(windows) { "nvcc.exe" } else { "nvcc" }));

    let library_name = if cfg!(windows) {
        "tembeam_cuda.lib"
    } else {
        "libtembeam_cuda.a"
    };
    let library_path = out_dir.join(library_name);

    // Keep IEEE double precision. In particular, do not add --use_fast_math.
    let architectures =
        env::var("TEMBEAM_CUDA_ARCHS").unwrap_or_else(|_| "60,70,75,80,86".to_owned());
    let parsed_architectures: Vec<&str> = architectures
        .split(',')
        .map(str::trim)
        .filter(|arch| !arch.is_empty())
        .collect();
    if parsed_architectures.is_empty() {
        panic!("TEMBEAM_CUDA_ARCHS must contain at least one compute capability, e.g. 86");
    }
    for architecture in &parsed_architectures {
        if !architecture
            .chars()
            .all(|character| character.is_ascii_digit())
        {
            panic!("invalid CUDA architecture `{architecture}`; expected digits such as 86");
        }
    }
    let newest = parsed_architectures[parsed_architectures.len() - 1];

    // Compile to stable object names before archiving.  `nvcc --lib` invoked
    // directly on `.cu` sources archives process-specific `tmpxft_*` paths,
    // making otherwise identical Windows builds byte-distinct.
    let sources = [
        "cuda/uniform_boris.cu",
        "cuda/glaser.cu",
        "cuda/map.cu",
        "cuda/static_fields.cu",
        "cuda/static_fields_v2.cu",
        "cuda/direct_coulomb.cu",
        "cuda/weighted_point_coulomb.cu",
        "cuda/electric_phasor_map.cu",
    ];
    let mut object_names = Vec::with_capacity(sources.len());
    for source in sources {
        let stem = Path::new(source)
            .file_stem()
            .and_then(|value| value.to_str())
            .expect("CUDA source must have a UTF-8 file stem");
        let object_name = format!("{stem}.{}", if cfg!(windows) { "obj" } else { "o" });
        let object_path = out_dir.join(&object_name);
        let mut compile = Command::new(&nvcc);
        compile
            .arg("-c")
            .arg(source)
            .arg("-o")
            .arg(&object_path)
            .arg("-O3")
            .arg("--std=c++14");
        for architecture in &parsed_architectures {
            compile.arg(format!(
                "-gencode=arch=compute_{architecture},code=sm_{architecture}"
            ));
        }
        compile.arg(format!(
            "-gencode=arch=compute_{newest},code=compute_{newest}"
        ));
        if cfg!(windows) {
            compile.arg("-Xcompiler=/O2").arg("-Xcompiler=/Brepro");
        } else {
            compile.arg("-Xcompiler=-fPIC");
        }
        run_cuda_command(&mut compile, &nvcc, &format!("compilation of {source}"));
        object_names.push(object_name);
    }

    let mut archive = Command::new(&nvcc);
    archive
        .current_dir(&out_dir)
        .arg("--lib")
        .args(&object_names)
        .arg("-o")
        .arg(library_name);
    if cfg!(windows) {
        archive.arg("-Xarchive=/Brepro");
    }
    run_cuda_command(&mut archive, &nvcc, "static-library creation");
    assert!(
        library_path.is_file(),
        "CUDA static library was not created"
    );

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=tembeam_cuda");
    if cfg!(windows) {
        // Make the final PE/CodeView timestamp and PDB identity content based
        // instead of wall-clock based.  Wheel timestamps are controlled
        // separately through SOURCE_DATE_EPOCH in the release build command.
        println!("cargo:rustc-link-arg=/Brepro");
        // Static cudart keeps the Python extension importable without mutating
        // os.add_dll_directory or requiring the CUDA toolkit bin directory at
        // runtime. The NVIDIA display driver remains the only GPU DLL contract.
        println!("cargo:rustc-link-lib=static=cudart_static");
        println!("cargo:rustc-link-lib=dylib=advapi32");
    } else {
        println!("cargo:rustc-link-lib=dylib=cudart");
    }
    if let Some(cuda_path) = cuda_path {
        let runtime_directory = if cfg!(windows) {
            cuda_path.join("lib").join("x64")
        } else {
            cuda_path.join("lib64")
        };
        if Path::new(&runtime_directory).is_dir() {
            println!(
                "cargo:rustc-link-search=native={}",
                runtime_directory.display()
            );
        }
    }
}
