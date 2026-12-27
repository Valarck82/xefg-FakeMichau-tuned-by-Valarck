   if (info->stage == MESA_SHADER_COMPUTE && binary->type == RADV_BINARY_TYPE_LEGACY && getenv("XEFG_EXPORT")) {
      struct radv_shader_binary_legacy *bin = (struct radv_shader_binary_legacy *)binary;
      const struct ac_shader_config *c = &binary->config;
      struct radv_shader_binary_layout x = radv_shader_binary_get_layout(bin);
      FILE *fp = fopen("body.bin", "wb");
      if (!fp || fwrite(x.code, 1, bin->code_size, fp) != bin->code_size || fclose(fp))
         abort();
      fp = fopen("config.json", "w");
      if (!fp) abort();
      fprintf(fp, "{\"sgprs\":%u,\"vgprs\":%u,\"lds\":%u,\"scratch\":%u,\"spills\":%u,"
                  "\"rsrc1\":%u,\"rsrc2\":%u,\"rsrc3\":%u,\"exec_bytes\":%u,\"code_bytes\":%u,"
                  "\"symbols_bytes\":%u,\"wave\":%u,\"float_mode\":%u,\"wgp\":%u,\"ordered\":%u,\"user_sgprs\":%u,\"input_sgprs\":%u}\n",
                  c->num_sgprs,c->num_vgprs,c->lds_size,c->scratch_bytes_per_wave,
                  c->spilled_vgprs+c->spilled_sgprs,c->rsrc1,c->rsrc2,c->rsrc3,
                  bin->exec_size,bin->code_size,bin->symbols_size,info->wave_size,c->float_mode,c->wgp_mode,c->mem_ordered,
                  args->num_user_sgprs,args->ac.num_sgprs_used);
      fclose(fp);
   }
