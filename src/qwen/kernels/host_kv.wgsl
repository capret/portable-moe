// Offloaded pages have the same word layout as GPU pages. Address the
// host-visible tail directly so sparse attention fetches only selected K/V.
@group(0) @binding(4) var<storage, read_write> host_words:array<u32>;

fn kv_load(at:u32)->u32{
    if(at>=KV_HOST_START){return host_words[at-KV_HOST_START];}
    return kv_words[at];
}
fn kv_store(at:u32,v:u32){
    if(at>=KV_HOST_START){host_words[at-KV_HOST_START]=v;}
    else{kv_words[at]=v;}
}
