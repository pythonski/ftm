<?php
/**
 * Plugin Name: Py Sim Dashboard
 * Description: Upload JSON scenarios to the Python API and plot results (2×2 grid) with Plotly.
 * Version: 1.0.1
 * Author: You
 */

function pysim_dashboard_register_assets() {
  $plugin_dir = plugin_dir_path(__FILE__);
  $plugin_url = plugin_dir_url(__FILE__);
  $js_path = $plugin_dir . 'pysim-dashboard.js';
  $js_ver = file_exists($js_path) ? filemtime($js_path) : '1.0.1';

  wp_register_script(
    'plotly',
    'https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js',
    array(),
    '2.35.2',
    true
  );

  wp_register_script(
    'pysim-dashboard',
    $plugin_url . 'pysim-dashboard.js',
    array('plotly'),
    $js_ver,
    true
  );
}
add_action('wp_enqueue_scripts', 'pysim_dashboard_register_assets');

function pysim_dashboard_shortcode($atts) {
  $atts = shortcode_atts(array(
    'api' => 'http://localhost:8000',
  ), $atts);

  // Enqueue only when shortcode is used
  wp_enqueue_script('plotly');
  wp_enqueue_script('pysim-dashboard');

  $api = esc_attr($atts['api']);
  return '<div id="pysim-dashboard" data-api="' . $api . '"></div>';
}
add_shortcode('py_sim_dashboard', 'pysim_dashboard_shortcode');